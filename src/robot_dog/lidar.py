"""Plant-side simulated 2D LiDAR raycaster and noisy VIO/SLAM pose proxy.

Strictly lives on the simulator (Plant) side so Navigator processes receive only
realistic range scans + noisy pose estimates without importing ``mujoco``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from robot_dog.config import LIDAR_MAX_RANGE_M, LIDAR_MIN_RANGE_M, LIDAR_NUM_RAYS
from robot_dog.protocol import PerceptionFrame


@dataclass(frozen=True)
class LidarConfig:
    """Noise and geometry configuration for simulated planar 2D LiDAR."""

    num_rays: int = LIDAR_NUM_RAYS
    min_range_m: float = LIDAR_MIN_RANGE_M
    max_range_m: float = LIDAR_MAX_RANGE_M
    mount_z_offset_m: float = 0.08
    range_noise_std: float = 0.02
    pose_xy_noise_std: float = 0.03
    pose_yaw_noise_std: float = 0.02
    vel_noise_std: float = 0.03
    noise_enabled: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.num_rays, bool) or not (4 <= self.num_rays <= 360):
            raise ValueError(f"num_rays must be an int in [4, 360], got {self.num_rays!r}")
        if not (
            math.isfinite(self.min_range_m)
            and math.isfinite(self.max_range_m)
            and 0.0 <= self.min_range_m < self.max_range_m
        ):
            raise ValueError("Expected 0 <= min_range_m < max_range_m")


def _quat_to_yaw(quat: np.ndarray) -> float:
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


class LidarSensorSuite:
    """Raycasts a 360° planar 2D LiDAR against static scene obstacles only."""

    def __init__(
        self,
        model: mujoco.MjModel,
        config: LidarConfig | None = None,
        *,
        seed: int = 0,
    ) -> None:
        self.model = model
        self.config = config if config is not None else LidarConfig()
        self._rng = np.random.default_rng(seed)

        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        if base_id < 0:
            raise ValueError("Model must define a body named 'base'")
        self._base_body_id = base_id

        self._angle_min = -math.pi
        self._angle_inc = (2.0 * math.pi) / self.config.num_rays
        self._local_angles = self._angle_min + np.arange(self.config.num_rays) * self._angle_inc
        self._pnt = np.zeros(3, dtype=np.float64)
        self._vec = np.zeros(3, dtype=np.float64)
        self._geom_id = np.zeros(1, dtype=np.int32)
        self._rot = np.zeros(9, dtype=np.float64)
        # Only raycast scene groups 0/1 (excludes Go2 visual group 2 & collision group 3).
        self._geomgroup = np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)

    def read(
        self,
        data: mujoco.MjData,
        *,
        seq: int,
        wall_time: float,
    ) -> PerceptionFrame:
        bx, by, bz = float(data.qpos[0]), float(data.qpos[1]), float(data.qpos[2])
        quat = data.qpos[3:7]
        true_yaw = _quat_to_yaw(quat)

        self._pnt[0] = bx
        self._pnt[1] = by
        self._pnt[2] = max(0.22, bz + self.config.mount_z_offset_m)
        self._vec[2] = 0.0

        cfg = self.config
        world_angles = true_yaw + self._local_angles
        cos_a = np.cos(world_angles)
        sin_a = np.sin(world_angles)

        ranges = np.empty(cfg.num_rays, dtype=np.float64)
        for i in range(cfg.num_rays):
            self._vec[0] = cos_a[i]
            self._vec[1] = sin_a[i]
            self._geom_id[0] = -1
            dist = mujoco.mj_ray(
                self.model,
                data,
                self._pnt,
                self._vec,
                self._geomgroup,
                1,
                self._base_body_id,
                self._geom_id,
            )
            hit_gid = int(self._geom_id[0])
            # Strictly accept static world geoms (body_id == 0) so Go2 limbs never self-occlude.
            is_static_world = hit_gid >= 0 and int(self.model.geom_bodyid[hit_gid]) == 0
            if is_static_world and 0.0 <= dist < cfg.max_range_m:
                if cfg.noise_enabled and cfg.range_noise_std > 0.0:
                    dist += float(self._rng.normal(0.0, cfg.range_noise_std))
                ranges[i] = min(cfg.max_range_m, max(cfg.min_range_m, dist))
            else:
                ranges[i] = cfg.max_range_m

        # Body-frame linear velocity proxy (noisy VIO/SLAM estimate).
        mujoco.mju_quat2Mat(self._rot, np.asarray(quat, dtype=np.float64))
        body_vel = self._rot.reshape(3, 3).T @ data.qvel[:3]
        vx, vy = float(body_vel[0]), float(body_vel[1])
        pose_x, pose_y, pose_yaw = bx, by, true_yaw

        if cfg.noise_enabled:
            if cfg.pose_xy_noise_std > 0.0:
                pose_x += float(self._rng.normal(0.0, cfg.pose_xy_noise_std))
                pose_y += float(self._rng.normal(0.0, cfg.pose_xy_noise_std))
            if cfg.pose_yaw_noise_std > 0.0:
                pose_yaw += float(self._rng.normal(0.0, cfg.pose_yaw_noise_std))
            if cfg.vel_noise_std > 0.0:
                vx += float(self._rng.normal(0.0, cfg.vel_noise_std))
                vy += float(self._rng.normal(0.0, cfg.vel_noise_std))

        return PerceptionFrame(
            seq=seq,
            sim_time=float(data.time),
            wall_time=float(wall_time),
            pose_xy=(pose_x, pose_y),
            pose_yaw=pose_yaw,
            vel_xy=(vx, vy),
            lidar_angle_min=self._angle_min,
            lidar_angle_increment=self._angle_inc,
            lidar_max_range=cfg.max_range_m,
            lidar_ranges=tuple(float(r) for r in ranges),
        )

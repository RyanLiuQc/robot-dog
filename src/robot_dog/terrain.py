"""Terrain scene loading, procedural heightfields, and live friction control."""

from __future__ import annotations

import math
from typing import Literal

import mujoco
import numpy as np

from robot_dog.assets import load_go2_model
from robot_dog.config import (
    FOOT_GEOM_NAMES,
    GO2_OBSTACLES_SCENE_XML,
    GO2_ROUGH_SCENE_XML,
    GO2_SCENE_XML,
    SIM_DT,
)

TerrainKind = Literal["flat", "rough", "obstacles"]


def populate_rough_heightfield(
    model: mujoco.MjModel,
    *,
    seed: int = 0,
    max_height: float = 0.06,
    flat_radius: float = 0.8,
    blend_width: float = 0.5,
) -> None:
    """Fill the ``rough_terrain`` heightfield with deterministic smooth undulations.

    Inside ``flat_radius`` around the origin the surface is exact ``0.0`` so the
    Go2 always spawns on level ground, ramping smoothly into rolling terrain.
    """
    if isinstance(max_height, bool) or not math.isfinite(max_height) or max_height < 0.0:
        raise ValueError(f"max_height must be finite and >= 0, got {max_height!r}")
    if isinstance(flat_radius, bool) or not math.isfinite(flat_radius) or flat_radius < 0.0:
        raise ValueError(f"flat_radius must be finite and >= 0, got {flat_radius!r}")
    if isinstance(blend_width, bool) or not math.isfinite(blend_width) or blend_width <= 0.0:
        raise ValueError(f"blend_width must be finite and > 0, got {blend_width!r}")

    hf_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_HFIELD, "rough_terrain")
    if hf_id < 0:
        raise ValueError("Model must define an hfield named 'rough_terrain'")

    nrow = int(model.hfield_nrow[hf_id])
    ncol = int(model.hfield_ncol[hf_id])
    size_x = float(model.hfield_size[hf_id, 0])
    size_y = float(model.hfield_size[hf_id, 1])
    elevation_scale = float(model.hfield_size[hf_id, 2])
    if elevation_scale <= 0.0:
        raise ValueError(f"Heightfield elevation scale must be > 0, got {elevation_scale}")
    if max_height > elevation_scale:
        raise ValueError(
            f"max_height ({max_height}) exceeds hfield elevation scale ({elevation_scale})"
        )

    xs = np.linspace(-size_x, size_x, ncol)
    ys = np.linspace(-size_y, size_y, nrow)
    grid_x, grid_y = np.meshgrid(xs, ys)
    radius = np.hypot(grid_x, grid_y)

    rng = np.random.default_rng(seed)
    field = np.zeros((nrow, ncol), dtype=np.float64)
    # Multi-frequency smooth sinusoids + random phases for organic uneven ground.
    for freq, amp in ((0.45, 0.45), (0.95, 0.30), (1.75, 0.15), (2.8, 0.10)):
        angle = rng.uniform(0.0, 2.0 * np.pi)
        phase_x = rng.uniform(0.0, 2.0 * np.pi)
        phase_y = rng.uniform(0.0, 2.0 * np.pi)
        u = grid_x * np.cos(angle) - grid_y * np.sin(angle)
        v = grid_x * np.sin(angle) + grid_y * np.cos(angle)
        field += amp * np.sin(freq * u + phase_x) * np.cos(freq * v + phase_y)

    # Lightly perturbed bumps averaged with a 3x3 box kernel for non-jagged contact.
    bumps = rng.uniform(-0.25, 0.25, size=(nrow, ncol))
    padded = np.pad(bumps, 1, mode="edge")
    smoothed = (
        padded[:-2, :-2]
        + padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + padded[1:-1, :-2]
        + padded[1:-1, 1:-1]
        + padded[1:-1, 2:]
        + padded[2:, :-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    ) / 9.0
    field = field + smoothed

    f_min = float(field.min())
    f_max = float(field.max())
    if f_max > f_min:
        normalized = (field - f_min) / (f_max - f_min)
    else:
        normalized = np.zeros_like(field)

    # Smooth cosine mask: exact 0 inside flat_radius, ramping to 1 over blend_width.
    t = np.clip((radius - flat_radius) / blend_width, 0.0, 1.0)
    mask = 0.5 * (1.0 - np.cos(np.pi * t))

    heights_m = normalized * mask * max_height
    adr = int(model.hfield_adr[hf_id])
    model.hfield_data[adr : adr + nrow * ncol] = (
        (heights_m / elevation_scale).astype(np.float32).ravel()
    )


def populate_obstacle_course(
    model: mujoco.MjModel,
    *,
    seed: int = 0,
    goal_xy: tuple[float, float] = (5.0, 0.0),
    spawn_clearance_m: float = 1.3,
    goal_clearance_m: float = 0.9,
    min_spacing_m: float = 1.25,
) -> tuple[tuple[float, float, float], ...]:
    """Deterministically place static ``obs_*`` cylinders along the start->goal corridor.

    Guarantees clearance from spawn ``(0, 0)``, ``goal_xy``, and pairwise gap
    ``>= min_spacing_m`` so a valid Go2 path exists. Returns placed ``(x, y, r)`` tuples.
    """
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    if not (math.isfinite(gx) and math.isfinite(gy)):
        raise ValueError(f"goal_xy must be finite, got {goal_xy!r}")

    obs_ids: list[int] = []
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if name is not None and name.startswith("obs_"):
            obs_ids.append(gid)
    obs_ids.sort()

    goal_marker_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "goal_marker")
    if goal_marker_id >= 0:
        model.geom_pos[goal_marker_id, 0] = gx
        model.geom_pos[goal_marker_id, 1] = gy

    rng = np.random.default_rng(seed)
    placed: list[tuple[float, float, float]] = []
    x_lo = 1.1
    x_hi = max(x_lo + 0.5, gx - 0.7)

    for idx, gid in enumerate(obs_ids):
        found: tuple[float, float, float] | None = None
        for _ in range(120):
            r = float(rng.uniform(0.18, 0.28))
            x = float(rng.uniform(x_lo, x_hi))
            y = float(rng.uniform(-2.4, 2.4))
            if math.hypot(x, y) < spawn_clearance_m + r:
                continue
            if math.hypot(x - gx, y - gy) < goal_clearance_m + r:
                continue
            if any(
                math.hypot(x - ox, y - oy) < (r + o_r + min_spacing_m)
                for ox, oy, o_r in placed
            ):
                continue
            found = (x, y, r)
            break

        if found is not None:
            x, y, r = found
            placed.append(found)
            half_h = float(model.geom_size[gid, 1])
            model.geom_size[gid, 0] = r
            model.geom_pos[gid, :] = (x, y, half_h)
        else:
            half_h = float(model.geom_size[gid, 1])
            model.geom_pos[gid, :] = (20.0 + idx * 1.5, 20.0, half_h)

    return tuple(placed)


def load_terrain_scene(
    terrain: TerrainKind = "flat",
    *,
    seed: int = 0,
    max_height: float = 0.06,
    goal_xy: tuple[float, float] = (5.0, 0.0),
    timestep: float = SIM_DT,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load the Go2 flat, rough, or obstacle-course scene and validate the robot contract."""
    if terrain == "flat":
        return load_go2_model(scene=True, xml_path=GO2_SCENE_XML, timestep=timestep)
    if terrain == "rough":
        model, data = load_go2_model(scene=True, xml_path=GO2_ROUGH_SCENE_XML, timestep=timestep)
        populate_rough_heightfield(model, seed=seed, max_height=max_height)
        mujoco.mj_forward(model, data)
        return model, data
    if terrain == "obstacles":
        model, data = load_go2_model(
            scene=True, xml_path=GO2_OBSTACLES_SCENE_XML, timestep=timestep
        )
        populate_obstacle_course(model, seed=seed, goal_xy=goal_xy)
        mujoco.mj_forward(model, data)
        return model, data
    raise ValueError(f"Unsupported terrain {terrain!r} (expected 'flat', 'rough', or 'obstacles')")


class FrictionController:
    """Scale sliding friction on both floor and Go2 foot geoms.

    In ``assets/unitree_go2/go2.xml`` the foot geoms have ``priority=1`` while
    the floor has ``priority=0``, so MuJoCo uses ONLY the foot geom's friction
    at contact unless both are updated.
    """

    def __init__(self, model: mujoco.MjModel) -> None:
        self._model = model
        floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        if floor_id < 0:
            raise ValueError("Model must define a geom named 'floor'")

        foot_ids: list[int] = []
        for name in FOOT_GEOM_NAMES:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid < 0:
                raise ValueError(f"Model must define foot geom {name!r}")
            foot_ids.append(gid)

        self._geom_ids: tuple[int, ...] = (floor_id, *foot_ids)
        self._base_sliding: dict[int, float] = {
            gid: float(model.geom_friction[gid, 0]) for gid in self._geom_ids
        }
        self._base_foot_friction = self._base_sliding[foot_ids[0]]
        self._scale = 1.0

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def base_foot_friction(self) -> float:
        return self._base_foot_friction

    @property
    def active_friction(self) -> float:
        return self._base_foot_friction * self._scale

    def set_scale(self, scale: float) -> float:
        """Apply a positive finite multiplier to sliding friction across floor and feet."""
        if isinstance(scale, bool) or not isinstance(scale, (int, float)):
            raise ValueError(f"friction scale must be a number, got {type(scale).__name__}")
        fscale = float(scale)
        if not math.isfinite(fscale) or fscale <= 0.0:
            raise ValueError(f"friction scale must be finite and > 0, got {scale!r}")

        for gid in self._geom_ids:
            self._model.geom_friction[gid, 0] = self._base_sliding[gid] * fscale
        self._scale = fscale
        return self.active_friction

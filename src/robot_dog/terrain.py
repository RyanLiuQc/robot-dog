"""Terrain scene loading, procedural heightfields, and live friction control."""

from __future__ import annotations

import math
from typing import Literal

import mujoco
import numpy as np

from robot_dog.assets import load_go2_model
from robot_dog.config import FOOT_GEOM_NAMES, GO2_ROUGH_SCENE_XML, GO2_SCENE_XML, SIM_DT

TerrainKind = Literal["flat", "rough"]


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


def load_terrain_scene(
    terrain: TerrainKind = "flat",
    *,
    seed: int = 0,
    max_height: float = 0.06,
    timestep: float = SIM_DT,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load the Go2 flat or rough terrain scene and validate the robot contract."""
    if terrain == "flat":
        return load_go2_model(scene=True, xml_path=GO2_SCENE_XML, timestep=timestep)
    if terrain == "rough":
        model, data = load_go2_model(scene=True, xml_path=GO2_ROUGH_SCENE_XML, timestep=timestep)
        populate_rough_heightfield(model, seed=seed, max_height=max_height)
        mujoco.mj_forward(model, data)
        return model, data
    raise ValueError(f"Unsupported terrain {terrain!r} (expected 'flat' or 'rough')")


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

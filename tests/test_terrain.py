"""Tests for flat/rough terrain scenes and FrictionController physics behavior."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from robot_dog.config import (
    DEFAULT_JOINT_ANGLES,
    DEFAULT_KD,
    DEFAULT_KP,
    FOOT_GEOM_NAMES,
    NUM_JOINTS,
)
from robot_dog.terrain import FrictionController, load_terrain_scene, populate_rough_heightfield


def test_flat_and_rough_scenes_load_and_step_stably() -> None:
    for kind in ("flat", "rough"):
        model, data = load_terrain_scene(kind, seed=7)
        for _ in range(500):
            mujoco.mj_step(model, data)
        assert np.all(np.isfinite(data.qpos))
        assert np.all(np.isfinite(data.qvel))

    with pytest.raises(ValueError, match="Unsupported terrain"):
        load_terrain_scene("mars")  # type: ignore[arg-type]


def test_rough_heightfield_flat_spawn_pad_and_deterministic() -> None:
    m1, _ = load_terrain_scene("rough", seed=42, max_height=0.06)
    m2, _ = load_terrain_scene("rough", seed=42, max_height=0.06)
    m3, _ = load_terrain_scene("rough", seed=99, max_height=0.06)

    hf_id = mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_HFIELD, "rough_terrain")
    nrow = int(m1.hfield_nrow[hf_id])
    ncol = int(m1.hfield_ncol[hf_id])
    size_x = float(m1.hfield_size[hf_id, 0])
    size_y = float(m1.hfield_size[hf_id, 1])
    elev = float(m1.hfield_size[hf_id, 2])
    adr = int(m1.hfield_adr[hf_id])

    h1 = m1.hfield_data[adr : adr + nrow * ncol].reshape(nrow, ncol)
    h2 = m2.hfield_data[adr : adr + nrow * ncol].reshape(nrow, ncol)
    h3 = m3.hfield_data[adr : adr + nrow * ncol].reshape(nrow, ncol)

    assert np.array_equal(h1, h2)
    assert not np.array_equal(h1, h3)

    xs = np.linspace(-size_x, size_x, ncol)
    ys = np.linspace(-size_y, size_y, nrow)
    gx, gy = np.meshgrid(xs, ys)
    r = np.hypot(gx, gy)

    assert np.all(h1[r <= 0.8] == 0.0)
    assert float(h1[r > 1.5].max() * elev) > 0.02
    assert float(h1.max() * elev) <= 0.06 + 1e-6


def test_populate_rough_heightfield_rejects_invalid_params() -> None:
    model, _ = load_terrain_scene("rough")
    with pytest.raises(ValueError, match="max_height"):
        populate_rough_heightfield(model, max_height=0.5)
    with pytest.raises(ValueError, match="flat_radius"):
        populate_rough_heightfield(model, flat_radius=-0.1)
    with pytest.raises(ValueError, match="blend_width"):
        populate_rough_heightfield(model, blend_width=0.0)


def test_friction_controller_scales_floor_and_all_feet() -> None:
    model, _ = load_terrain_scene("flat")
    ctrl = FrictionController(model)
    assert ctrl.scale == pytest.approx(1.0)
    assert ctrl.active_friction == pytest.approx(0.8)

    new_mu = ctrl.set_scale(0.15)
    assert new_mu == pytest.approx(0.8 * 0.15)
    assert ctrl.active_friction == pytest.approx(0.8 * 0.15)

    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    assert model.geom_friction[floor_id, 0] == pytest.approx(1.0 * 0.15)
    for name in FOOT_GEOM_NAMES:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert model.geom_friction[gid, 0] == pytest.approx(0.8 * 0.15)

    with pytest.raises(ValueError, match="friction scale"):
        ctrl.set_scale(0.0)
    with pytest.raises(ValueError, match="friction scale"):
        ctrl.set_scale(float("nan"))


def _measure_shove_displacement(friction_scale: float) -> float:
    model, data = load_terrain_scene("flat")
    friction = FrictionController(model)
    friction.set_scale(friction_scale)

    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    qpos_adr = np.array(
        [int(model.jnt_qposadr[int(model.actuator_trnid[i, 0])]) for i in range(NUM_JOINTS)]
    )
    dof_adr = np.array(
        [int(model.jnt_dofadr[int(model.actuator_trnid[i, 0])]) for i in range(NUM_JOINTS)]
    )
    q_ref = np.asarray(DEFAULT_JOINT_ANGLES, dtype=np.float64)
    limits = np.array([float(model.actuator_ctrlrange[i, 1]) for i in range(NUM_JOINTS)])

    for step in range(500):
        q = data.qpos[qpos_adr]
        dq = data.qvel[dof_adr]
        tau = DEFAULT_KP * (q_ref - q) - DEFAULT_KD * dq
        data.ctrl[:] = np.clip(tau, -limits, limits)
        if 150 <= step < 350:
            data.xfrc_applied[base_id, :3] = (0.0, 70.0, 0.0)
        else:
            data.xfrc_applied[base_id, :] = 0.0
        mujoco.mj_step(model, data)

    return float(abs(data.qpos[1]))


def test_ice_friction_produces_strictly_more_lateral_slip() -> None:
    disp_nominal = _measure_shove_displacement(1.0)
    disp_ice = _measure_shove_displacement(0.1)
    assert disp_ice > disp_nominal + 0.05, (
        f"Expected significantly more slip on ice ({disp_ice:.3f} m) "
        f"than nominal friction ({disp_nominal:.3f} m)"
    )

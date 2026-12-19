"""Alignment helpers ensuring ``go2_mjx.xml`` matches ``go2.xml`` + ``ActuatorBank``."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from robot_dog.config import (
    ACTUATOR_NAMES,
    DEFAULT_JOINT_ANGLES,
    FOOT_GEOM_NAMES,
    JOINT_NAMES,
    NUM_JOINTS,
    OBS_DIM,
)
from robot_dog.training_spec import TrainingSpec

_DEFAULT_Q = np.asarray(DEFAULT_JOINT_ANGLES, dtype=np.float64)
_WORLD_GRAVITY_UNIT = np.array([0.0, 0.0, -1.0], dtype=np.float64)


@dataclass(frozen=True)
class MjxIndexMap:
    """Explicit name-resolved indices into ``go2_mjx.xml`` (never relies on sensor order)."""

    base_body_id: int
    imu_site_id: int
    floor_geom_id: int
    foot_geom_ids: tuple[int, ...]
    qpos_adrs: np.ndarray
    dof_adrs: np.ndarray
    actuator_ids: np.ndarray


def configure_mjx_model(model: mujoco.MjModel, spec: TrainingSpec) -> MjxIndexMap:
    """Align a loaded ``scene_mjx.xml`` / ``go2_mjx.xml`` model to ``TrainingSpec``.

    ``go2_mjx.xml`` ships with ``kp=50, forcerange=±24`` and its ``<sensor>``
    block orders legs ``FL, RL, FR, RR`` instead of ``FL, FR, RL, RR``. This
    function overwrites actuator gains/limits to match ``ActuatorBank`` on
    ``go2.xml`` and returns explicit ``JOINT_NAMES``-ordered index arrays.
    """
    model.opt.timestep = spec.sim_dt

    base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    if base_body_id < 0:
        raise ValueError("MJX model must define a body named 'base'")
    imu_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu")
    if imu_site_id < 0:
        raise ValueError("MJX model must define a site named 'imu'")
    floor_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if floor_geom_id < 0:
        raise ValueError("MJX model must define a geom named 'floor'")

    foot_ids: list[int] = []
    for fname in FOOT_GEOM_NAMES:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, fname)
        if gid < 0:
            raise ValueError(f"MJX model missing foot geom {fname!r}")
        foot_ids.append(gid)

    qpos_adrs: list[int] = []
    dof_adrs: list[int] = []
    actuator_ids: list[int] = []
    for jname, aname, limit in zip(JOINT_NAMES, ACTUATOR_NAMES, spec.torque_limits, strict=True):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
        if jid < 0 or aid < 0:
            raise ValueError(f"MJX model missing joint {jname!r} or actuator {aname!r}")
        if int(model.actuator_trnid[aid, 0]) != jid:
            raise ValueError(f"Actuator {aname!r} is not attached to joint {jname!r}")
        if (
            model.actuator_gaintype[aid] != mujoco.mjtGain.mjGAIN_FIXED
            or model.actuator_biastype[aid] != mujoco.mjtBias.mjBIAS_AFFINE
            or model.actuator_dyntype[aid] != mujoco.mjtDyn.mjDYN_NONE
        ):
            raise ValueError(
                f"Actuator {aname!r} must use fixed gain, affine bias, and no dynamics"
            )

        # Configure <general> actuator to exact PD law: tau = kp * (ctrl - q) - kd * dq
        model.actuator_gainprm[aid, :] = 0.0
        model.actuator_gainprm[aid, 0] = spec.kp
        model.actuator_biasprm[aid, :] = 0.0
        model.actuator_biasprm[aid, 1] = -spec.kp
        model.actuator_biasprm[aid, 2] = -spec.kd
        model.actuator_forcelimited[aid] = 1
        model.actuator_forcerange[aid, 0] = -limit
        model.actuator_forcerange[aid, 1] = limit

        # Widen ctrlrange so target_pos is never silently clipped differently from ActuatorBank.
        if model.jnt_limited[jid]:
            j_lo, j_hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
            model.actuator_ctrllimited[aid] = 1
            model.actuator_ctrlrange[aid, 0] = j_lo - 1.0
            model.actuator_ctrlrange[aid, 1] = j_hi + 1.0
        else:
            model.actuator_ctrllimited[aid] = 0

        qpos_adrs.append(int(model.jnt_qposadr[jid]))
        dof_adrs.append(int(model.jnt_dofadr[jid]))
        actuator_ids.append(aid)

    return MjxIndexMap(
        base_body_id=base_body_id,
        imu_site_id=imu_site_id,
        floor_geom_id=floor_geom_id,
        foot_geom_ids=tuple(foot_ids),
        qpos_adrs=np.asarray(qpos_adrs, dtype=np.intp),
        dof_adrs=np.asarray(dof_adrs, dtype=np.intp),
        actuator_ids=np.asarray(actuator_ids, dtype=np.intp),
    )


def build_obs_from_mjdata(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    idx_map: MjxIndexMap,
    velocity_cmd: tuple[float, float, float],
    last_action: np.ndarray,
) -> np.ndarray:
    """Reference 45-dim observation builder matching both MJX env and ``StateEstimator``."""
    vel6 = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(
        model, data, mujoco.mjtObj.mjOBJ_SITE, idx_map.imu_site_id, vel6, 1
    )
    gyro = vel6[:3]
    rot = data.site_xmat[idx_map.imu_site_id].reshape(3, 3)
    proj_g = rot.T @ _WORLD_GRAVITY_UNIT
    q_rel = data.qpos[idx_map.qpos_adrs] - _DEFAULT_Q
    dq = data.qvel[idx_map.dof_adrs]

    obs = np.empty(OBS_DIM, dtype=np.float32)
    obs[0:3] = gyro
    obs[3:6] = proj_g
    obs[6:9] = velocity_cmd
    obs[9 : 9 + NUM_JOINTS] = q_rel
    obs[9 + NUM_JOINTS : 9 + 2 * NUM_JOINTS] = dq
    obs[9 + 2 * NUM_JOINTS : OBS_DIM] = last_action
    return obs

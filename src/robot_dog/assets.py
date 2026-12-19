"""Unitree Go2 MuJoCo Menagerie model loading and contract validation."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from robot_dog.config import (
    ACTUATOR_NAMES,
    DEFAULT_JOINT_ANGLES,
    GO2_MODEL_XML,
    GO2_SCENE_XML,
    JOINT_NAMES,
    NUM_JOINTS,
    SIM_DT,
    TORQUE_LIMITS,
)


def validate_go2_model(model: mujoco.MjModel) -> None:
    """Validate that a loaded MuJoCo model matches robot_dog.config contracts."""
    if model.nu != NUM_JOINTS:
        raise ValueError(f"Expected {NUM_JOINTS} actuators, got {model.nu}")

    imu_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu")
    if imu_id < 0:
        raise ValueError("Model must define an 'imu' site")

    act_names = tuple(
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)
    )
    if act_names != ACTUATOR_NAMES:
        raise ValueError(f"Actuator names mismatch: got {act_names}, expected {ACTUATOR_NAMES}")

    joint_names = tuple(
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[i, 0]))
        for i in range(model.nu)
    )
    if joint_names != JOINT_NAMES:
        raise ValueError(f"Joint names mismatch: got {joint_names}, expected {JOINT_NAMES}")

    for i, limit in enumerate(TORQUE_LIMITS):
        if model.actuator_trntype[i] != mujoco.mjtTrn.mjTRN_JOINT:
            raise ValueError(f"Actuator {act_names[i]} must use mjTRN_JOINT transmission")
        if not np.isclose(float(model.actuator_gear[i, 0]), 1.0):
            raise ValueError(
                f"Actuator {act_names[i]} must have unit gear ratio, "
                f"got {model.actuator_gear[i, 0]}"
            )
        if not model.actuator_ctrllimited[i]:
            raise ValueError(f"Actuator {act_names[i]} must have ctrllimited=True")
        lo, hi = float(model.actuator_ctrlrange[i, 0]), float(model.actuator_ctrlrange[i, 1])
        if not (np.isclose(lo, -limit) and np.isclose(hi, limit)):
            raise ValueError(
                f"Actuator {act_names[i]} ctrlrange=({lo}, {hi}) != ({-limit}, {limit})"
            )
        if model.actuator_forcelimited[i]:
            flo = float(model.actuator_forcerange[i, 0])
            fhi = float(model.actuator_forcerange[i, 1])
            if not (np.isclose(flo, -limit) and np.isclose(fhi, limit)):
                raise ValueError(
                    f"Actuator {act_names[i]} forcerange=({flo}, {fhi}) != ({-limit}, {limit})"
                )

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key_id >= 0:
        key_qpos = model.key_qpos[key_id]
        for i, expected in enumerate(DEFAULT_JOINT_ANGLES):
            joint_id = int(model.actuator_trnid[i, 0])
            qpos_adr = int(model.jnt_qposadr[joint_id])
            if not np.isclose(float(key_qpos[qpos_adr]), expected):
                raise ValueError(
                    f"Keyframe 'home' joint {JOINT_NAMES[i]}={key_qpos[qpos_adr]} != {expected}"
                )


def load_go2_model(
    *,
    scene: bool = True,
    xml_path: Path | None = None,
    timestep: float = SIM_DT,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load the Unitree Go2 MuJoCo model, reset to standing pose, and validate."""
    if isinstance(timestep, bool) or not math.isfinite(timestep) or timestep <= 0.0:
        raise ValueError(f"timestep must be a positive finite float, got {timestep!r}")

    path = xml_path if xml_path is not None else (GO2_SCENE_XML if scene else GO2_MODEL_XML)
    if not path.is_file():
        raise FileNotFoundError(f"Go2 model XML not found: {path}")

    model = mujoco.MjModel.from_xml_path(str(path))
    model.opt.timestep = timestep
    validate_go2_model(model)

    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    else:
        data.qpos[2] = 0.27
        data.qpos[3] = 1.0
        for i, angle in enumerate(DEFAULT_JOINT_ANGLES):
            joint_id = int(model.actuator_trnid[i, 0])
            qpos_adr = int(model.jnt_qposadr[joint_id])
            data.qpos[qpos_adr] = angle

    # go2.xml's home keyframe stores joint angles in ctrl; motors take torque (Nm).
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)
    return model, data

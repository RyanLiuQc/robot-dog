"""Single source of truth linking Colab MJX training and local SITL runtime.

IMPORTANT: This module MUST NOT import ``mujoco`` or ``jax``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from robot_dog.config import (
    ACTION_CLIP,
    ACTION_DIM,
    ACTION_SCALE,
    DEFAULT_JOINT_ANGLES,
    DEFAULT_TROT_HISTORY_LEN,
    JOINT_NAMES,
    MAX_OBS_HISTORY_LEN,
    OBS_DIM,
    POLICY_DT,
    RECOVERY_ACTION_CLIP,
    RECOVERY_ACTION_SCALE,
    TORQUE_LIMITS,
)

VALID_SKILLS: tuple[str, ...] = ("locomotion", "recover")

_METADATA_KEYS_REQUIRED = (
    "obs_dim",
    "action_dim",
    "action_scale",
    "action_clip",
    "joint_names",
    "default_joint_angles",
)


def _check_range(name: str, lo_hi: tuple[float, float], *, positive: bool) -> None:
    if len(lo_hi) != 2:
        raise ValueError(f"{name} must have length 2, got {lo_hi!r}")
    lo, hi = lo_hi
    if (
        isinstance(lo, bool)
        or isinstance(hi, bool)
        or not (math.isfinite(lo) and math.isfinite(hi))
    ):
        raise ValueError(f"{name} entries must be finite floats, got {lo_hi!r}")
    if lo > hi:
        raise ValueError(f"{name} min ({lo}) must be <= max ({hi})")
    if positive and lo <= 0.0:
        raise ValueError(f"{name} entries must be > 0, got {lo_hi!r}")


def _parse_strict_int(name: str, raw: str) -> int:
    text = raw.strip()
    if not text or not (text.isascii() and text.isdigit()):
        raise ValueError(f"ONNX metadata {name} must be a positive integer, got {raw!r}")
    val = int(text)
    if val < 1:
        raise ValueError(f"ONNX metadata {name} must be a positive integer, got {raw!r}")
    return val


@dataclass(frozen=True)
class TrainingSpec:
    """Shared contract for MJX PPO training, domain randomization, and ONNX export."""

    kp: float = 35.0
    kd: float = 0.5
    sim_dt: float = 0.004
    policy_dt: float = POLICY_DT
    obs_history_len: int = 1
    action_dim: int = ACTION_DIM
    action_scale: float = ACTION_SCALE
    action_clip: float = ACTION_CLIP
    skill: str = "locomotion"
    joint_names: tuple[str, ...] = JOINT_NAMES
    default_joint_angles: tuple[float, ...] = DEFAULT_JOINT_ANGLES
    torque_limits: tuple[float, ...] = TORQUE_LIMITS
    hidden_dims: tuple[int, ...] = (128, 128)
    activation: str = "tanh"
    output_tanh: bool = True
    enable_domain_randomization: bool = True
    friction_range: tuple[float, float] = (0.15, 1.2)
    mass_delta_range: tuple[float, float] = (-1.5, 1.5)
    kp_scale_range: tuple[float, float] = (0.85, 1.15)
    kd_scale_range: tuple[float, float] = (0.8, 1.2)
    push_vel_range: tuple[float, float] = (-0.6, 0.6)

    def __post_init__(self) -> None:
        if (
            isinstance(self.obs_history_len, bool)
            or not isinstance(self.obs_history_len, int)
            or not (1 <= self.obs_history_len <= MAX_OBS_HISTORY_LEN)
        ):
            raise ValueError(
                f"obs_history_len must be an int in [1, {MAX_OBS_HISTORY_LEN}], "
                f"got {self.obs_history_len!r}"
            )
        if self.action_dim != ACTION_DIM:
            raise ValueError(
                f"action_dim ({self.action_dim}) must match config.ACTION_DIM ({ACTION_DIM})"
            )
        if self.skill not in VALID_SKILLS:
            raise ValueError(f"skill must be one of {VALID_SKILLS}, got {self.skill!r}")
        exp_scale = RECOVERY_ACTION_SCALE if self.skill == "recover" else ACTION_SCALE
        exp_clip = RECOVERY_ACTION_CLIP if self.skill == "recover" else ACTION_CLIP
        if not math.isclose(self.action_scale, exp_scale, rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError(
                f"action_scale ({self.action_scale}) must match {exp_scale} "
                f"for skill={self.skill!r}"
            )
        if not math.isclose(self.action_clip, exp_clip, rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError(
                f"action_clip ({self.action_clip}) must match {exp_clip} "
                f"for skill={self.skill!r}"
            )
        if self.kp < 0.0 or not math.isfinite(self.kp):
            raise ValueError(f"kp must be finite and >= 0, got {self.kp!r}")
        if self.kd < 0.0 or not math.isfinite(self.kd):
            raise ValueError(f"kd must be finite and >= 0, got {self.kd!r}")
        if self.sim_dt <= 0.0 or self.policy_dt <= 0.0:
            raise ValueError("sim_dt and policy_dt must be > 0")
        substeps = round(self.policy_dt / self.sim_dt)
        if substeps < 1 or not math.isclose(substeps * self.sim_dt, self.policy_dt, abs_tol=1e-9):
            raise ValueError(
                f"policy_dt ({self.policy_dt}) must be an integer multiple "
                f"of sim_dt ({self.sim_dt})"
            )
        if self.activation != "tanh":
            raise ValueError(f"Only 'tanh' activation is supported, got {self.activation!r}")
        if not self.hidden_dims or any(d <= 0 for d in self.hidden_dims):
            raise ValueError(f"hidden_dims must be positive ints, got {self.hidden_dims!r}")
        _check_range("friction_range", self.friction_range, positive=True)
        _check_range("mass_delta_range", self.mass_delta_range, positive=False)
        _check_range("kp_scale_range", self.kp_scale_range, positive=True)
        _check_range("kd_scale_range", self.kd_scale_range, positive=True)
        _check_range("push_vel_range", self.push_vel_range, positive=False)

    @property
    def obs_dim(self) -> int:
        return OBS_DIM * self.obs_history_len

    @classmethod
    def trotting(cls, *, enable_domain_randomization: bool = True) -> TrainingSpec:
        """Preset for V2 agile 5-frame history-conditioned trotting."""
        return cls(
            kp=35.0,
            kd=0.5,
            obs_history_len=DEFAULT_TROT_HISTORY_LEN,
            hidden_dims=(256, 128),
            enable_domain_randomization=enable_domain_randomization,
            friction_range=(0.20, 1.2),
            push_vel_range=(-0.45, 0.45),
        )

    @classmethod
    def recovery(cls, *, enable_domain_randomization: bool = True) -> TrainingSpec:
        """Preset for V2 dedicated fall-recovery ('get-up') policy."""
        return cls(
            kp=45.0,
            kd=1.0,
            obs_history_len=DEFAULT_TROT_HISTORY_LEN,
            action_scale=RECOVERY_ACTION_SCALE,
            action_clip=RECOVERY_ACTION_CLIP,
            hidden_dims=(256, 128),
            skill="recover",
            enable_domain_randomization=enable_domain_randomization,
            friction_range=(0.25, 1.2),
            mass_delta_range=(-1.5, 1.5),
            kp_scale_range=(0.85, 1.15),
            kd_scale_range=(0.8, 1.2),
            push_vel_range=(0.0, 0.0),
        )

    @property
    def physics_substeps(self) -> int:
        return round(self.policy_dt / self.sim_dt)

    def to_onnx_metadata(self) -> dict[str, str]:
        """Serialize runtime-compatibility metadata for embedding inside ``policy.onnx``."""
        return {
            "obs_dim": str(self.obs_dim),
            "obs_history_len": str(self.obs_history_len),
            "action_dim": str(self.action_dim),
            "action_scale": f"{self.action_scale:.8g}",
            "action_clip": f"{self.action_clip:.8g}",
            "skill": self.skill,
            "kp": f"{self.kp:.8g}",
            "kd": f"{self.kd:.8g}",
            "joint_names": ",".join(self.joint_names),
            "default_joint_angles": ",".join(f"{v:.8g}" for v in self.default_joint_angles),
            "activation": self.activation,
            "output_tanh": "1" if self.output_tanh else "0",
            "domain_randomized": "1" if self.enable_domain_randomization else "0",
        }


def validate_onnx_metadata(
    metadata: Mapping[str, str],
    *,
    expected_obs_dim: int | None = None,
    expected_skill: str | None = None,
) -> dict[str, float]:
    """Validate embedded ONNX contract metadata against local ``config.py``.

    Returns parsed ``{"kp": ..., "kd": ...}`` when present. Legacy policies
    without any contract metadata return an empty dict.
    """
    if "skill" in metadata:
        raw_skill = metadata["skill"]
        if raw_skill not in VALID_SKILLS:
            raise ValueError(f"ONNX skill must be one of {VALID_SKILLS}, got {raw_skill!r}")
        if expected_skill is not None and raw_skill != expected_skill:
            raise ValueError(
                f"ONNX metadata skill={raw_skill!r} != expected_skill={expected_skill!r}"
            )

    if not any(key in metadata for key in _METADATA_KEYS_REQUIRED):
        if expected_skill is not None and expected_skill != "locomotion":
            raise ValueError(
                f"Legacy policy has no metadata; cannot load as skill={expected_skill!r}"
            )
        return {}

    missing = [key for key in _METADATA_KEYS_REQUIRED if key not in metadata]
    if missing:
        raise ValueError(f"Incomplete ONNX metadata (missing {missing})")

    skill = metadata.get("skill", "locomotion")

    if "obs_history_len" in metadata:
        hist_len = _parse_strict_int("obs_history_len", metadata["obs_history_len"])
        if not (1 <= hist_len <= MAX_OBS_HISTORY_LEN):
            raise ValueError(
                f"ONNX obs_history_len={hist_len} out of range [1, {MAX_OBS_HISTORY_LEN}]"
            )
    else:
        hist_len = 1

    meta_obs_dim = _parse_strict_int("obs_dim", metadata["obs_dim"])
    if meta_obs_dim != OBS_DIM * hist_len:
        raise ValueError(
            f"ONNX obs_dim={meta_obs_dim} != config.OBS_DIM * obs_history_len "
            f"({OBS_DIM} * {hist_len} = {OBS_DIM * hist_len})"
        )
    if expected_obs_dim is not None and meta_obs_dim != expected_obs_dim:
        raise ValueError(
            f"ONNX metadata obs_dim={meta_obs_dim} != model input obs_dim={expected_obs_dim}"
        )
    if _parse_strict_int("action_dim", metadata["action_dim"]) != ACTION_DIM:
        raise ValueError(
            f"ONNX action_dim={metadata['action_dim']} != config.ACTION_DIM={ACTION_DIM}"
        )
    exp_scale = RECOVERY_ACTION_SCALE if skill == "recover" else ACTION_SCALE
    exp_clip = RECOVERY_ACTION_CLIP if skill == "recover" else ACTION_CLIP
    if not math.isclose(float(metadata["action_scale"]), exp_scale, rel_tol=1e-5, abs_tol=1e-6):
        raise ValueError(
            f"ONNX action_scale={metadata['action_scale']} != expected {exp_scale} "
            f"for skill={skill!r}"
        )
    if not math.isclose(float(metadata["action_clip"]), exp_clip, rel_tol=1e-5, abs_tol=1e-6):
        raise ValueError(
            f"ONNX action_clip={metadata['action_clip']} != expected {exp_clip} "
            f"for skill={skill!r}"
        )
    if tuple(metadata["joint_names"].split(",")) != JOINT_NAMES:
        raise ValueError(
            f"ONNX joint_names mismatch: {metadata['joint_names']!r} != {','.join(JOINT_NAMES)!r}"
        )
    meta_q = tuple(float(v) for v in metadata["default_joint_angles"].split(","))
    if len(meta_q) != len(DEFAULT_JOINT_ANGLES) or any(
        not math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6)
        for a, b in zip(meta_q, DEFAULT_JOINT_ANGLES, strict=True)
    ):
        raise ValueError("ONNX default_joint_angles do not match config.DEFAULT_JOINT_ANGLES")

    gains: dict[str, float] = {}
    for key in ("kp", "kd"):
        if key in metadata:
            val = float(metadata[key])
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Invalid ONNX metadata {key}={metadata[key]!r}")
            gains[key] = val
    return gains

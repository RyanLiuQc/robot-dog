"""Deterministic multi-seed headless CPU SITL robustness benchmark suite."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from robot_dog.actuators import ActuatorBank
from robot_dog.config import (
    ACTION_DIM,
    CONTROL_DT,
    DEFAULT_JOINT_ANGLES,
    DEFAULT_KD,
    DEFAULT_KP,
    JOINT_NAMES,
    MAX_TILT_RAD,
    NUM_JOINTS,
    PHYSICS_SUBSTEPS,
    POLICY_DECIMATION,
    SIM_DT,
)
from robot_dog.estimator import (
    ObsHistoryBuffer,
    StateEstimator,
    quat_to_projected_gravity,
    tilt_from_projected_gravity,
)
from robot_dog.policy import OnnxPolicy, action_to_target_pos
from robot_dog.protocol import MotorCommand
from robot_dog.sensors import LatencyBuffer, NoiseConfig, ProprioceptiveSensorSuite
from robot_dog.terrain import FrictionController, TerrainKind, load_terrain_scene
from robot_dog.training_spec import validate_onnx_metadata

FRICTION_LADDER_SCALES: tuple[float, ...] = (1.0, 0.5, 0.3125, 0.1875, 0.125)


@dataclass(frozen=True)
class ScenarioSpec:
    """Definition of one headless robustness benchmark scenario."""

    name: str
    terrain: TerrainKind
    friction_scale: float
    cmd_vx: float
    cmd_vy: float = 0.0
    cmd_yaw: float = 0.0
    shove_force_n: float = 0.0
    shove_time_s: float = 1.0
    shove_duration_s: float = 0.1


DEFAULT_SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(name="flat_nominal", terrain="flat", friction_scale=1.0, cmd_vx=0.5),
    ScenarioSpec(
        name="push_recovery",
        terrain="flat",
        friction_scale=1.0,
        cmd_vx=0.3,
        shove_force_n=80.0,
        shove_time_s=1.0,
    ),
    ScenarioSpec(
        name="ice_slip",
        terrain="flat",
        friction_scale=0.25,
        cmd_vx=0.3,
        shove_force_n=40.0,
        shove_time_s=1.0,
    ),
    ScenarioSpec(name="rough_terrain", terrain="rough", friction_scale=1.0, cmd_vx=0.3),
)


@dataclass(frozen=True)
class ScenarioResult:
    """Aggregated multi-seed metrics for one scenario."""

    name: str
    trials: int
    survival_rate: float
    vel_rmse_x: float
    vel_rmse_y: float
    yaw_rmse: float
    mean_base_height: float
    torque_saturation_rate: float
    mean_mech_power_w: float
    cost_of_transport: float | None


@dataclass(frozen=True)
class BenchmarkReport:
    """Full robustness & inference report for a single exported ONNX policy."""

    policy_path: str
    policy_label: str
    obs_history_len: int
    domain_randomized: bool | None
    kp: float
    kd: float
    seeds: int
    episode_s: float
    scenarios: tuple[ScenarioResult, ...]
    min_friction_survived: float | None
    onnx_mean_ms: float
    onnx_p99_ms: float


def _run_episode(
    policy: OnnxPolicy,
    scenario: ScenarioSpec,
    *,
    seed: int,
    episode_s: float,
    kp: float,
    kd: float,
    noise_enabled: bool,
    sensor_delay_steps: int,
) -> dict[str, Any]:
    model, data = load_terrain_scene(scenario.terrain, seed=seed, timestep=SIM_DT)
    friction = FrictionController(model)
    friction.set_scale(scenario.friction_scale)

    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    total_mass = float(np.sum(model.body_mass))
    gravity = float(np.linalg.norm(model.opt.gravity))

    qpos_adrs = np.asarray(
        [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
         for n in JOINT_NAMES],
        dtype=np.intp,
    )
    dof_adrs = np.asarray(
        [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
         for n in JOINT_NAMES],
        dtype=np.intp,
    )

    sensors = ProprioceptiveSensorSuite(model, noise=NoiseConfig(enabled=noise_enabled), seed=seed)
    delay = LatencyBuffer(delay_steps=sensor_delay_steps)
    estimator = StateEstimator(ema_alpha=1.0, max_tilt_rad=MAX_TILT_RAD)
    obs_history = ObsHistoryBuffer(history_len=policy.obs_history_len)
    bank = ActuatorBank()

    kp_tuple = (float(kp),) * NUM_JOINTS
    kd_tuple = (float(kd),) * NUM_JOINTS
    zero_ff = (0.0,) * NUM_JOINTS
    last_action = np.zeros(ACTION_DIM, dtype=np.float32)
    target_pos = DEFAULT_JOINT_ANGLES
    cmd_vel = (scenario.cmd_vx, scenario.cmd_vy, scenario.cmd_yaw)

    total_ticks = max(1, round(episode_s / CONTROL_DT))
    settle_ticks = min(total_ticks // 2, round(0.4 / CONTROL_DT))
    shove_start_tick = round(scenario.shove_time_s / CONTROL_DT)
    if scenario.shove_force_n > 0.0 and shove_start_tick >= total_ticks:
        raise ValueError(
            f"Scenario {scenario.name!r}: shove_time_s ({scenario.shove_time_s}) "
            f"must be < episode_s ({episode_s})"
        )
    shove_end_tick = shove_start_tick + max(1, round(scenario.shove_duration_s / CONTROL_DT))

    rng = np.random.default_rng(seed)
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    shove_vec = np.array(
        [
            scenario.shove_force_n * math.cos(angle),
            scenario.shove_force_n * math.sin(angle),
            0.0,
        ],
        dtype=np.float64,
    )
    shove_active = False

    err_vx_sq: list[float] = []
    err_vy_sq: list[float] = []
    err_yaw_sq: list[float] = []
    heights: list[float] = []
    speeds: list[float] = []
    powers: list[float] = []
    survived = True

    for tick in range(total_ticks):
        if scenario.shove_force_n > 0.0 and shove_start_tick <= tick < shove_end_tick:
            data.xfrc_applied[base_id, :3] = shove_vec
            shove_active = True
        elif shove_active:
            data.xfrc_applied[base_id, :3] = 0.0
            shove_active = False

        raw_sensor = sensors.read(data, seq=tick, wall_time=tick * CONTROL_DT)
        delayed = delay.push_and_pop(raw_sensor)
        est = estimator.update(delayed, cmd_vel, last_action)

        if tick % POLICY_DECIMATION == 0:
            stacked_obs = obs_history.push(est.obs)
            last_action = policy.infer(stacked_obs)
            target_pos = action_to_target_pos(last_action)

        motor_cmd = MotorCommand(
            seq=tick,
            timestamp=tick * CONTROL_DT,
            target_pos=target_pos,
            kp=kp_tuple,
            kd=kd_tuple,
            torque_ff=zero_ff,
            enable=True,
        )

        substep_power = 0.0
        for _ in range(PHYSICS_SUBSTEPS):
            q = data.qpos[qpos_adrs]
            dq = data.qvel[dof_adrs]
            torques = bank.compute_torques(q, dq, motor_cmd, watchdog_ok=True)
            data.ctrl[:] = torques
            substep_power += float(np.sum(np.abs(torques * dq)))
            mujoco.mj_step(model, data)
        last_power = substep_power / PHYSICS_SUBSTEPS

        # Ground-truth evaluation metrics (never fed back into estimator/policy).
        quat = tuple(float(v) for v in data.qpos[3:7])
        proj_g = quat_to_projected_gravity(quat)  # type: ignore[arg-type]
        tilt = tilt_from_projected_gravity(proj_g)
        base_z = float(data.qpos[2])

        rot = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot, np.asarray(quat, dtype=np.float64))
        local_linvel = rot.reshape(3, 3).T @ data.qvel[:3]
        yaw_rate = float(data.qvel[5])

        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            survived = False
            break
        if tick >= settle_ticks and (tilt > MAX_TILT_RAD or base_z < 0.12):
            survived = False
            break

        heights.append(base_z)
        err_vx_sq.append(float((local_linvel[0] - scenario.cmd_vx) ** 2))
        err_vy_sq.append(float((local_linvel[1] - scenario.cmd_vy) ** 2))
        err_yaw_sq.append(float((yaw_rate - scenario.cmd_yaw) ** 2))
        speeds.append(float(np.linalg.norm(local_linvel[:2])))
        powers.append(last_power)

    if not heights or heights[-1] < 0.12:
        survived = False

    nan_f = float("nan")
    return {
        "survived": survived,
        "active_friction": friction.active_friction,
        "err_vx_sq": float(np.mean(err_vx_sq)) if err_vx_sq else nan_f,
        "err_vy_sq": float(np.mean(err_vy_sq)) if err_vy_sq else nan_f,
        "err_yaw_sq": float(np.mean(err_yaw_sq)) if err_yaw_sq else nan_f,
        "mean_height": float(np.mean(heights)) if heights else 0.0,
        "sat_rate": bank.saturation_rate,
        "mean_power": float(np.mean(powers)) if powers else 0.0,
        "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
        "weight_n": total_mass * gravity,
    }


def evaluate_policy_robustness(
    policy_path: Path | str,
    *,
    label: str | None = None,
    seeds: int = 5,
    episode_s: float = 3.0,
    kp: float | None = None,
    kd: float | None = None,
    noise_enabled: bool = True,
    sensor_delay_steps: int = 1,
    scenarios: Sequence[ScenarioSpec] = DEFAULT_SCENARIOS,
) -> BenchmarkReport:
    """Evaluate an exported ONNX policy across deterministic multi-seed SITL scenarios."""
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 1:
        raise ValueError(f"seeds must be an int >= 1, got {seeds!r}")
    if (
        isinstance(episode_s, bool)
        or not isinstance(episode_s, (int, float))
        or not math.isfinite(episode_s)
        or episode_s <= 0.0
    ):
        raise ValueError(f"episode_s must be finite and > 0, got {episode_s!r}")

    path = Path(policy_path)
    policy = OnnxPolicy(path)
    meta_gains = validate_onnx_metadata(policy.metadata, expected_obs_dim=policy.obs_dim)
    eff_kp = meta_gains.get("kp", DEFAULT_KP) if kp is None else float(kp)
    eff_kd = meta_gains.get("kd", DEFAULT_KD) if kd is None else float(kd)
    dr_raw = policy.metadata.get("domain_randomized")
    dr_flag = None if dr_raw is None else (dr_raw == "1")

    results: list[ScenarioResult] = []
    for scenario in scenarios:
        trials = [
            _run_episode(
                policy,
                scenario,
                seed=seed,
                episode_s=episode_s,
                kp=eff_kp,
                kd=eff_kd,
                noise_enabled=noise_enabled,
                sensor_delay_steps=sensor_delay_steps,
            )
            for seed in range(seeds)
        ]
        mean_speed = float(np.mean([t["mean_speed"] for t in trials]))
        mean_power = float(np.mean([t["mean_power"] for t in trials]))
        weight_n = float(np.mean([t["weight_n"] for t in trials]))
        # Guard CoT so stationary balancing policies do not divide by ~0 speed.
        cot = (
            None
            if mean_speed < 0.05 or weight_n <= 0.0
            else mean_power / (weight_n * mean_speed)
        )
        results.append(
            ScenarioResult(
                name=scenario.name,
                trials=len(trials),
                survival_rate=float(np.mean([1.0 if t["survived"] else 0.0 for t in trials])),
                vel_rmse_x=float(math.sqrt(np.mean([t["err_vx_sq"] for t in trials]))),
                vel_rmse_y=float(math.sqrt(np.mean([t["err_vy_sq"] for t in trials]))),
                yaw_rmse=float(math.sqrt(np.mean([t["err_yaw_sq"] for t in trials]))),
                mean_base_height=float(np.mean([t["mean_height"] for t in trials])),
                torque_saturation_rate=float(np.mean([t["sat_rate"] for t in trials])),
                mean_mech_power_w=mean_power,
                cost_of_transport=cot,
            )
        )

    # Snapshot ONNX latency strictly from the core scenario workload.
    pm = policy.build_metrics()

    # Friction-ladder sweep (35 N planar tap at t=0.8 s, balance survival check).
    min_mu_survived: float | None = None
    ladder_ep_s = min(episode_s, 2.0)
    for scale in FRICTION_LADDER_SCALES:
        ladder_spec = ScenarioSpec(
            name=f"ladder_{scale}",
            terrain="flat",
            friction_scale=scale,
            cmd_vx=0.2,
            shove_force_n=35.0,
            shove_time_s=min(0.8, ladder_ep_s * 0.4),
        )
        outcome = _run_episode(
            policy,
            ladder_spec,
            seed=0,
            episode_s=ladder_ep_s,
            kp=eff_kp,
            kd=eff_kd,
            noise_enabled=noise_enabled,
            sensor_delay_steps=sensor_delay_steps,
        )
        if outcome["survived"]:
            min_mu_survived = float(outcome["active_friction"])
        else:
            break

    return BenchmarkReport(
        policy_path=str(path),
        policy_label=label if label is not None else path.stem,
        obs_history_len=policy.obs_history_len,
        domain_randomized=dr_flag,
        kp=eff_kp,
        kd=eff_kd,
        seeds=seeds,
        episode_s=float(episode_s),
        scenarios=tuple(results),
        min_friction_survived=min_mu_survived,
        onnx_mean_ms=pm.mean_ms,
        onnx_p99_ms=pm.p99_ms,
    )


def report_to_dict(report: BenchmarkReport) -> dict[str, Any]:
    return asdict(report)


def format_markdown_table(reports: Sequence[BenchmarkReport]) -> str:
    """Format one or more ``BenchmarkReport`` objects into a compact Markdown table."""
    lines = [
        "| Policy | Scenario | Survival | vx RMSE | vy RMSE | yaw RMSE | Height | Sat % | CoT |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rep in reports:
        for sc in rep.scenarios:
            cot_str = (
                "n/a (static)"
                if sc.cost_of_transport is None
                else f"{sc.cost_of_transport:.2f}"
            )
            lines.append(
                f"| {rep.policy_label} | {sc.name} | {sc.survival_rate * 100:5.0f}% | "
                f"{sc.vel_rmse_x:.3f} m/s | {sc.vel_rmse_y:.3f} m/s | {sc.yaw_rmse:.3f} rad/s | "
                f"{sc.mean_base_height:.3f} m | {sc.torque_saturation_rate * 100:.1f}% | "
                f"{cot_str} |"
            )
    return "\n".join(lines)

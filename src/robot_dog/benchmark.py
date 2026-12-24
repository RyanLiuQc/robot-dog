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
    PERCEPTION_DECIMATION,
    PHYSICS_SUBSTEPS,
    POLICY_DECIMATION,
    RECOVERY_HOLD_TICKS,
    RECOVERY_MAX_DURATION_S,
    SIM_DT,
    SKILL_HANDOFF_DURATION_S,
)
from robot_dog.estimator import (
    ObsHistoryBuffer,
    StateEstimator,
    quat_to_projected_gravity,
    tilt_from_projected_gravity,
)
from robot_dog.lidar import LidarConfig, LidarSensorSuite
from robot_dog.navigator import (
    LocalOccupancyGrid,
    astar_plan,
    dwa_select_velocity,
    select_lookahead,
)
from robot_dog.policy import OnnxPolicy, action_to_target_pos
from robot_dog.protocol import MotorCommand
from robot_dog.sensors import LatencyBuffer, NoiseConfig, ProprioceptiveSensorSuite
from robot_dog.supervisor import SkillState, SkillSupervisor, SupervisorConfig, TargetSmoother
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


@dataclass(frozen=True)
class RecoveryScenarioSpec:
    """Definition of one fall-recovery benchmark scenario."""

    name: str
    roll_deg: float
    friction_scale: float = 1.0
    cmd_vx: float = 0.5
    episode_s: float = 6.5


DEFAULT_RECOVERY_SCENARIOS: tuple[RecoveryScenarioSpec, ...] = (
    RecoveryScenarioSpec(name="side_fall", roll_deg=95.0, friction_scale=1.0, cmd_vx=0.5),
    RecoveryScenarioSpec(name="upside_down", roll_deg=175.0, friction_scale=1.0, cmd_vx=0.5),
    RecoveryScenarioSpec(name="side_fall_ice", roll_deg=95.0, friction_scale=0.35, cmd_vx=0.4),
)


@dataclass(frozen=True)
class RecoveryScenarioResult:
    """Aggregated multi-seed metrics for one fall-recovery scenario."""

    name: str
    trials: int
    recovery_rate: float
    mean_time_to_feet_s: float | None
    mean_handoff_torque_jump_nm: float
    torque_saturation_rate: float
    final_base_height: float


@dataclass(frozen=True)
class RecoveryBenchmarkReport:
    """Full knockdown recovery report for a dual-policy SkillSupervisor stack."""

    trot_policy_path: str
    recover_policy_path: str
    seeds: int
    scenarios: tuple[RecoveryScenarioResult, ...]


def _roll_yaw_to_quat(roll_rad: float, yaw_rad: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll_rad), math.sin(0.5 * roll_rad)
    cy, sy = math.cos(0.5 * yaw_rad), math.sin(0.5 * yaw_rad)
    q = np.array([cr * cy, sr * cy, sr * sy, cr * sy], dtype=np.float64)
    return q / np.linalg.norm(q)


def _run_recovery_episode(
    trot_policy: OnnxPolicy,
    recover_policy: OnnxPolicy,
    scenario: RecoveryScenarioSpec,
    *,
    seed: int,
    trot_kp: float,
    trot_kd: float,
    rec_kp: float,
    rec_kd: float,
    noise_enabled: bool,
    sensor_delay_steps: int,
    recover_hold_ticks: int,
    max_recovery_s: float,
    handoff_ticks: int,
) -> dict[str, Any]:
    model, data = load_terrain_scene("flat", seed=seed, timestep=SIM_DT)
    friction = FrictionController(model)
    friction.set_scale(scenario.friction_scale)

    qpos_adrs = np.asarray(
        [
            int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in JOINT_NAMES
        ],
        dtype=np.intp,
    )
    dof_adrs = np.asarray(
        [
            int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in JOINT_NAMES
        ],
        dtype=np.intp,
    )

    rng = np.random.default_rng(seed)
    sign = 1.0 if seed % 2 == 0 else -1.0
    roll_rad = sign * math.radians(scenario.roll_deg)
    yaw_rad = float(rng.uniform(-math.pi, math.pi))
    data.qpos[0:3] = (0.0, 0.0, 0.16)
    data.qpos[3:7] = _roll_yaw_to_quat(roll_rad, yaw_rad)
    data.qpos[qpos_adrs] = np.asarray(DEFAULT_JOINT_ANGLES, dtype=np.float64) + rng.uniform(
        -0.25, 0.25, size=NUM_JOINTS
    )
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    sensors = ProprioceptiveSensorSuite(model, noise=NoiseConfig(enabled=noise_enabled), seed=seed)
    delay = LatencyBuffer(delay_steps=sensor_delay_steps)
    estimator = StateEstimator(ema_alpha=1.0, max_tilt_rad=MAX_TILT_RAD)
    trot_hist = ObsHistoryBuffer(history_len=trot_policy.obs_history_len)
    rec_hist = ObsHistoryBuffer(history_len=recover_policy.obs_history_len)
    supervisor = SkillSupervisor(
        SupervisorConfig(
            has_recovery_policy=True,
            fall_tilt_rad=MAX_TILT_RAD,
            recover_hold_ticks=recover_hold_ticks,
            max_recovery_s=max_recovery_s,
            handoff_ticks=handoff_ticks,
        )
    )
    smoother = TargetSmoother(handoff_ticks=handoff_ticks)
    bank = ActuatorBank()

    last_action = np.zeros(ACTION_DIM, dtype=np.float32)
    target_pos = DEFAULT_JOINT_ANGLES
    active_kp, active_kd = float(trot_kp), float(trot_kd)
    last_out_target = DEFAULT_JOINT_ANGLES
    last_out_kp, last_out_kd = float(trot_kp), float(trot_kd)
    zero_ff = (0.0,) * NUM_JOINTS
    cmd_vel = (scenario.cmd_vx, 0.0, 0.0)
    force_policy = True
    prev_torques: np.ndarray | None = None
    max_handoff_jump = 0.0
    handoff_monitor_left = 0
    time_to_feet_s: float | None = None
    diverged = False

    total_ticks = max(1, round(scenario.episode_s / CONTROL_DT))
    for tick in range(total_ticks):
        now = tick * CONTROL_DT
        raw_sensor = sensors.read(data, seq=tick, wall_time=now)
        delayed = delay.push_and_pop(raw_sensor)
        obs_cmd = (0.0, 0.0, 0.0) if supervisor.state == SkillState.RECOVER else cmd_vel
        est = estimator.update(delayed, obs_cmd, last_action)
        gyro_norm = float(np.linalg.norm(est.gyro))

        new_skill, switched = supervisor.update(
            now=now,
            tilt_rad=est.tilt_rad,
            gyro_norm=gyro_norm,
            is_fallen=est.is_fallen,
            cmd_vel=cmd_vel,
            emergency_stop=False,
        )
        safe = new_skill != SkillState.ESTOP

        if switched:
            smoother.start_blend(last_out_target, last_out_kp, last_out_kd)
            handoff_monitor_left = max(1, handoff_ticks)
            last_action = np.zeros(ACTION_DIM, dtype=np.float32)
            force_policy = True
            active_obs = est.obs.copy()
            active_obs[9 + 2 * NUM_JOINTS :] = 0.0
            if new_skill == SkillState.RECOVER:
                rec_hist.reset()
                active_kp, active_kd = float(rec_kp), float(rec_kd)
                active_obs[6:9] = (0.0, 0.0, 0.0)
            else:
                trot_hist.reset()
                active_kp, active_kd = float(trot_kp), float(trot_kd)
                active_obs[6:9] = cmd_vel
                if time_to_feet_s is None and supervisor.recovery_successes >= 1:
                    time_to_feet_s = now
        else:
            active_obs = est.obs

        if safe and (force_policy or tick % POLICY_DECIMATION == 0):
            if new_skill == SkillState.RECOVER:
                pol, hist = recover_policy, rec_hist
            else:
                pol, hist = trot_policy, trot_hist
            stacked = hist.push(active_obs)
            last_action = pol.infer(stacked)
            target_pos = action_to_target_pos(
                last_action, action_scale=pol.action_scale, action_clip=pol.action_clip
            )
            force_policy = False

        if safe:
            out_target, out_kp, out_kd = smoother.apply(target_pos, active_kp, active_kd)
        else:
            out_target, out_kp, out_kd = target_pos, active_kp, active_kd
        last_out_target = out_target
        last_out_kp, last_out_kd = out_kp, out_kd

        motor_cmd = MotorCommand(
            seq=tick,
            timestamp=now,
            target_pos=out_target,
            kp=(out_kp,) * NUM_JOINTS,
            kd=(out_kd,) * NUM_JOINTS,
            torque_ff=zero_ff,
            enable=safe,
        )
        for _ in range(PHYSICS_SUBSTEPS):
            q = data.qpos[qpos_adrs]
            dq = data.qvel[dof_adrs]
            torques = bank.compute_torques(q, dq, motor_cmd, watchdog_ok=True)
            data.ctrl[:] = torques
            mujoco.mj_step(model, data)

        if handoff_monitor_left > 0:
            if prev_torques is not None and np.all(np.isfinite(torques)):
                jump = float(np.max(np.abs(torques - prev_torques)))
                if math.isfinite(jump):
                    max_handoff_jump = max(max_handoff_jump, jump)
            handoff_monitor_left -= 1
        if np.all(np.isfinite(torques)):
            prev_torques = torques.copy()

        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            diverged = True
            break

    if diverged:
        return {
            "recovered": False,
            "time_to_feet_s": None,
            "max_handoff_jump_nm": max_handoff_jump if math.isfinite(max_handoff_jump) else 0.0,
            "sat_rate": bank.saturation_rate if math.isfinite(bank.saturation_rate) else 0.0,
            "final_z": 0.0,
        }

    quat = tuple(float(v) for v in data.qpos[3:7])
    final_tilt = tilt_from_projected_gravity(quat_to_projected_gravity(quat))  # type: ignore[arg-type]
    final_z = float(data.qpos[2])
    recovered = (
        supervisor.recovery_successes >= 1 and final_tilt < 0.6 and final_z > 0.18
    )
    return {
        "recovered": recovered,
        "time_to_feet_s": time_to_feet_s if recovered else None,
        "max_handoff_jump_nm": max_handoff_jump,
        "sat_rate": bank.saturation_rate,
        "final_z": final_z,
    }


def evaluate_recovery_benchmark(
    trot_policy_path: Path | str,
    recover_policy_path: Path | str,
    *,
    seeds: int = 5,
    noise_enabled: bool = True,
    sensor_delay_steps: int = 1,
    recover_hold_ticks: int = RECOVERY_HOLD_TICKS,
    max_recovery_s: float = RECOVERY_MAX_DURATION_S,
    handoff_duration_s: float = SKILL_HANDOFF_DURATION_S,
    scenarios: Sequence[RecoveryScenarioSpec] = DEFAULT_RECOVERY_SCENARIOS,
) -> RecoveryBenchmarkReport:
    """Evaluate dual-policy SkillSupervisor knockdown recovery across scenarios."""
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 1:
        raise ValueError(f"seeds must be an int >= 1, got {seeds!r}")
    trot_pol = OnnxPolicy(trot_policy_path)
    rec_pol = OnnxPolicy(recover_policy_path)
    trot_gains = validate_onnx_metadata(
        trot_pol.metadata, expected_obs_dim=trot_pol.obs_dim, expected_skill="locomotion"
    )
    rec_gains = validate_onnx_metadata(
        rec_pol.metadata, expected_obs_dim=rec_pol.obs_dim, expected_skill="recover"
    )
    trot_kp = trot_gains.get("kp", DEFAULT_KP)
    trot_kd = trot_gains.get("kd", DEFAULT_KD)
    rec_kp = rec_gains.get("kp", trot_kp)
    rec_kd = rec_gains.get("kd", trot_kd)
    handoff_ticks = max(0, round(handoff_duration_s / CONTROL_DT))

    results: list[RecoveryScenarioResult] = []
    for scenario in scenarios:
        trials = [
            _run_recovery_episode(
                trot_pol,
                rec_pol,
                scenario,
                seed=seed,
                trot_kp=trot_kp,
                trot_kd=trot_kd,
                rec_kp=rec_kp,
                rec_kd=rec_kd,
                noise_enabled=noise_enabled,
                sensor_delay_steps=sensor_delay_steps,
                recover_hold_ticks=recover_hold_ticks,
                max_recovery_s=max_recovery_s,
                handoff_ticks=handoff_ticks,
            )
            for seed in range(seeds)
        ]
        times = [t["time_to_feet_s"] for t in trials if t["time_to_feet_s"] is not None]
        results.append(
            RecoveryScenarioResult(
                name=scenario.name,
                trials=len(trials),
                recovery_rate=float(np.mean([1.0 if t["recovered"] else 0.0 for t in trials])),
                mean_time_to_feet_s=float(np.mean(times)) if times else None,
                mean_handoff_torque_jump_nm=float(
                    np.mean([t["max_handoff_jump_nm"] for t in trials])
                ),
                torque_saturation_rate=float(np.mean([t["sat_rate"] for t in trials])),
                final_base_height=float(np.mean([t["final_z"] for t in trials])),
            )
        )

    return RecoveryBenchmarkReport(
        trot_policy_path=str(trot_policy_path),
        recover_policy_path=str(recover_policy_path),
        seeds=seeds,
        scenarios=tuple(results),
    )


def format_recovery_markdown_table(report: RecoveryBenchmarkReport) -> str:
    """Format a ``RecoveryBenchmarkReport`` into a compact Markdown table."""
    lines = [
        "| Scenario | Recovery % | Mean Time-to-Feet | Handoff Torque Jump "
        "| Sat % | Final Height |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sc in report.scenarios:
        ttf = "n/a" if sc.mean_time_to_feet_s is None else f"{sc.mean_time_to_feet_s:.2f} s"
        lines.append(
            f"| {sc.name} | {sc.recovery_rate * 100:5.0f}% | {ttf} | "
            f"{sc.mean_handoff_torque_jump_nm:.2f} Nm | {sc.torque_saturation_rate * 100:.1f}% | "
            f"{sc.final_base_height:.3f} m |"
        )
    return "\n".join(lines)


@dataclass(frozen=True)
class NavigationBenchmarkReport:
    """Multi-seed autonomous LiDAR obstacle-course navigation benchmark summary."""

    trot_policy_path: str
    recover_policy_path: str | None
    seeds: int
    goal_xy: tuple[float, float]
    max_episode_s: float
    goal_completion_rate: float
    zero_collision_rate: float
    survival_rate: float
    mean_time_to_goal_s: float | None
    mean_path_efficiency: float | None
    plan_p50_ms: float
    plan_p99_ms: float


def _run_navigation_episode(
    trot_policy: OnnxPolicy,
    recover_policy: OnnxPolicy | None,
    *,
    seed: int,
    goal_xy: tuple[float, float],
    max_episode_s: float,
    trot_kp: float,
    trot_kd: float,
    rec_kp: float,
    rec_kd: float,
    noise_enabled: bool,
    sensor_delay_steps: int,
    goal_tolerance_m: float,
) -> dict[str, Any]:
    import time

    model, data = load_terrain_scene("obstacles", seed=seed, goal_xy=goal_xy, timestep=SIM_DT)
    obs_geom_ids = {
        gid
        for gid in range(model.ngeom)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith("obs_")
    }
    qpos_adrs = np.asarray(
        [
            int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in JOINT_NAMES
        ],
        dtype=np.intp,
    )
    dof_adrs = np.asarray(
        [
            int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in JOINT_NAMES
        ],
        dtype=np.intp,
    )

    sensors = ProprioceptiveSensorSuite(model, noise=NoiseConfig(enabled=noise_enabled), seed=seed)
    delay = LatencyBuffer(delay_steps=sensor_delay_steps)
    lidar = LidarSensorSuite(
        model, config=LidarConfig(noise_enabled=noise_enabled), seed=seed
    )
    grid = LocalOccupancyGrid()
    estimator = StateEstimator(ema_alpha=1.0, max_tilt_rad=MAX_TILT_RAD)
    trot_hist = ObsHistoryBuffer(history_len=trot_policy.obs_history_len)
    rec_hist = (
        ObsHistoryBuffer(history_len=recover_policy.obs_history_len)
        if recover_policy is not None
        else None
    )
    handoff_ticks = max(0, round(SKILL_HANDOFF_DURATION_S / CONTROL_DT))
    supervisor = SkillSupervisor(
        SupervisorConfig(
            has_recovery_policy=recover_policy is not None,
            fall_tilt_rad=MAX_TILT_RAD,
            recover_hold_ticks=RECOVERY_HOLD_TICKS,
            max_recovery_s=RECOVERY_MAX_DURATION_S,
            handoff_ticks=handoff_ticks,
        )
    )
    smoother = TargetSmoother(handoff_ticks=handoff_ticks)
    bank = ActuatorBank()

    last_action = np.zeros(ACTION_DIM, dtype=np.float32)
    target_pos = DEFAULT_JOINT_ANGLES
    active_kp, active_kd = float(trot_kp), float(trot_kd)
    last_out_target = DEFAULT_JOINT_ANGLES
    last_out_kp, last_out_kd = float(trot_kp), float(trot_kd)
    zero_ff = (0.0,) * NUM_JOINTS
    cmd_vel = (0.0, 0.0, 0.0)
    force_policy = True
    plan_times_ms: list[float] = []

    prev_xy = (float(data.qpos[0]), float(data.qpos[1]))
    straight_dist = max(1e-6, math.hypot(goal_xy[0] - prev_xy[0], goal_xy[1] - prev_xy[1]))
    path_len = 0.0
    collided = False
    goal_reached = False
    survived = True
    time_to_goal_s: float | None = None

    total_ticks = max(1, round(max_episode_s / CONTROL_DT))
    for tick in range(total_ticks):
        now = tick * CONTROL_DT
        if tick % PERCEPTION_DECIMATION == 0:
            scan = lidar.read(data, seq=tick // PERCEPTION_DECIMATION, wall_time=now)
            t0 = time.perf_counter()
            hit_pts = grid.update_scan(scan)
            occ_pts = grid.occupied_world_points(near_xy=scan.pose_xy, radius_m=2.6)
            obs_pts = (
                np.vstack((hit_pts, occ_pts))
                if (hit_pts.shape[0] > 0 and occ_pts.shape[0] > 0)
                else (hit_pts if hit_pts.shape[0] > 0 else occ_pts)
            )
            costmap = grid.build_costmap()
            path = astar_plan(grid, costmap, scan.pose_xy, goal_xy)
            if not path:
                cmd_vel = (0.0, 0.0, 0.0)
            else:
                lookahead = select_lookahead(path, scan.pose_xy, goal_xy)
                cmd_vel = dwa_select_velocity(
                    scan.pose_xy,
                    scan.pose_yaw,
                    cmd_vel,
                    lookahead,
                    goal_xy,
                    obs_pts,
                    goal_tolerance_m=goal_tolerance_m,
                )
            plan_times_ms.append((time.perf_counter() - t0) * 1000.0)

        raw_sensor = sensors.read(data, seq=tick, wall_time=now)
        delayed = delay.push_and_pop(raw_sensor)
        obs_cmd = (0.0, 0.0, 0.0) if supervisor.state == SkillState.RECOVER else cmd_vel
        est = estimator.update(delayed, obs_cmd, last_action)
        new_skill, switched = supervisor.update(
            now=now,
            tilt_rad=est.tilt_rad,
            gyro_norm=float(np.linalg.norm(est.gyro)),
            is_fallen=est.is_fallen,
            cmd_vel=cmd_vel,
            emergency_stop=False,
        )
        safe = new_skill != SkillState.ESTOP

        if switched:
            smoother.start_blend(last_out_target, last_out_kp, last_out_kd)
            last_action = np.zeros(ACTION_DIM, dtype=np.float32)
            force_policy = True
            active_obs = est.obs.copy()
            active_obs[9 + 2 * NUM_JOINTS :] = 0.0
            if new_skill == SkillState.RECOVER and rec_hist is not None:
                rec_hist.reset()
                active_kp, active_kd = float(rec_kp), float(rec_kd)
                active_obs[6:9] = (0.0, 0.0, 0.0)
            else:
                trot_hist.reset()
                active_kp, active_kd = float(trot_kp), float(trot_kd)
                active_obs[6:9] = cmd_vel
        else:
            active_obs = est.obs

        if safe and (force_policy or tick % POLICY_DECIMATION == 0):
            if (
                new_skill == SkillState.RECOVER
                and recover_policy is not None
                and rec_hist is not None
            ):
                pol, hist = recover_policy, rec_hist
            else:
                pol, hist = trot_policy, trot_hist
            last_action = pol.infer(hist.push(active_obs))
            target_pos = action_to_target_pos(
                last_action, action_scale=pol.action_scale, action_clip=pol.action_clip
            )
            force_policy = False

        out_target, out_kp, out_kd = (
            smoother.apply(target_pos, active_kp, active_kd)
            if safe
            else (target_pos, active_kp, active_kd)
        )
        last_out_target = out_target
        last_out_kp, last_out_kd = out_kp, out_kd

        motor_cmd = MotorCommand(
            seq=tick,
            timestamp=now,
            target_pos=out_target,
            kp=(out_kp,) * NUM_JOINTS,
            kd=(out_kd,) * NUM_JOINTS,
            torque_ff=zero_ff,
            enable=safe,
        )
        for _ in range(PHYSICS_SUBSTEPS):
            q = data.qpos[qpos_adrs]
            dq = data.qvel[dof_adrs]
            torques = bank.compute_torques(q, dq, motor_cmd, watchdog_ok=True)
            data.ctrl[:] = torques
            mujoco.mj_step(model, data)
            if not collided:
                for ci in range(int(data.ncon)):
                    c = data.contact[ci]
                    if int(c.geom1) in obs_geom_ids or int(c.geom2) in obs_geom_ids:
                        collided = True
                        break

        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            survived = False
            break

        cur_xy = (float(data.qpos[0]), float(data.qpos[1]))
        path_len += math.hypot(cur_xy[0] - prev_xy[0], cur_xy[1] - prev_xy[1])
        prev_xy = cur_xy

        if math.hypot(goal_xy[0] - cur_xy[0], goal_xy[1] - cur_xy[1]) <= goal_tolerance_m:
            goal_reached = True
            time_to_goal_s = now
            break

        if not safe and supervisor.state == SkillState.ESTOP:
            survived = False
            break

    eff_straight = max(1e-6, straight_dist - goal_tolerance_m)
    return {
        "goal_reached": goal_reached,
        "collided": collided,
        "survived": survived,
        "time_to_goal_s": time_to_goal_s,
        "efficiency": (eff_straight / max(eff_straight, path_len)) if goal_reached else None,
        "plan_times_ms": plan_times_ms,
    }


def evaluate_navigation_benchmark(
    trot_policy_path: Path | str,
    *,
    recover_policy_path: Path | str | None = None,
    seeds: int = 5,
    goal_xy: tuple[float, float] = (5.0, 0.0),
    max_episode_s: float = 22.0,
    noise_enabled: bool = True,
    sensor_delay_steps: int = 1,
    goal_tolerance_m: float = 0.45,
) -> NavigationBenchmarkReport:
    """Evaluate closed-loop LiDAR + A* + DWA navigation across obstacle-course seeds."""
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 1:
        raise ValueError(f"seeds must be an int >= 1, got {seeds!r}")
    if not (math.isfinite(max_episode_s) and max_episode_s > 0.0):
        raise ValueError(f"max_episode_s must be finite and > 0, got {max_episode_s!r}")
    if not (math.isfinite(goal_tolerance_m) and goal_tolerance_m > 0.0):
        raise ValueError(f"goal_tolerance_m must be finite and > 0, got {goal_tolerance_m!r}")
    if not (math.isfinite(goal_xy[0]) and math.isfinite(goal_xy[1])):
        raise ValueError(f"goal_xy must be finite, got {goal_xy!r}")
    trot_pol = OnnxPolicy(trot_policy_path)
    trot_gains = validate_onnx_metadata(
        trot_pol.metadata, expected_obs_dim=trot_pol.obs_dim, expected_skill="locomotion"
    )
    trot_kp = trot_gains.get("kp", DEFAULT_KP)
    trot_kd = trot_gains.get("kd", DEFAULT_KD)

    rec_pol: OnnxPolicy | None = None
    rec_kp, rec_kd = trot_kp, trot_kd
    if recover_policy_path is not None:
        rec_pol = OnnxPolicy(recover_policy_path)
        rec_gains = validate_onnx_metadata(
            rec_pol.metadata, expected_obs_dim=rec_pol.obs_dim, expected_skill="recover"
        )
        rec_kp = rec_gains.get("kp", trot_kp)
        rec_kd = rec_gains.get("kd", trot_kd)

    trials = [
        _run_navigation_episode(
            trot_pol,
            rec_pol,
            seed=seed,
            goal_xy=goal_xy,
            max_episode_s=max_episode_s,
            trot_kp=trot_kp,
            trot_kd=trot_kd,
            rec_kp=rec_kp,
            rec_kd=rec_kd,
            noise_enabled=noise_enabled,
            sensor_delay_steps=sensor_delay_steps,
            goal_tolerance_m=goal_tolerance_m,
        )
        for seed in range(seeds)
    ]
    all_plans = [t for tr in trials for t in tr["plan_times_ms"]]
    ttg = [tr["time_to_goal_s"] for tr in trials if tr["time_to_goal_s"] is not None]
    eff = [tr["efficiency"] for tr in trials if tr["efficiency"] is not None]
    return NavigationBenchmarkReport(
        trot_policy_path=str(trot_policy_path),
        recover_policy_path=None if recover_policy_path is None else str(recover_policy_path),
        seeds=seeds,
        goal_xy=goal_xy,
        max_episode_s=float(max_episode_s),
        goal_completion_rate=float(np.mean([1.0 if tr["goal_reached"] else 0.0 for tr in trials])),
        zero_collision_rate=float(np.mean([0.0 if tr["collided"] else 1.0 for tr in trials])),
        survival_rate=float(np.mean([1.0 if tr["survived"] else 0.0 for tr in trials])),
        mean_time_to_goal_s=float(np.mean(ttg)) if ttg else None,
        mean_path_efficiency=float(np.mean(eff)) if eff else None,
        plan_p50_ms=float(np.percentile(all_plans, 50)) if all_plans else 0.0,
        plan_p99_ms=float(np.percentile(all_plans, 99)) if all_plans else 0.0,
    )


def format_navigation_markdown_table(report: NavigationBenchmarkReport) -> str:
    """Format a ``NavigationBenchmarkReport`` into a compact Markdown table."""
    ttg = "n/a" if report.mean_time_to_goal_s is None else f"{report.mean_time_to_goal_s:.2f} s"
    eff = "n/a" if report.mean_path_efficiency is None else f"{report.mean_path_efficiency:.2f}"
    return "\n".join(
        [
            "| Metric | Result |",
            "| :--- | :---: |",
            (
                f"| Goal Completion (`{report.seeds}` seeds) | "
                f"{report.goal_completion_rate * 100:.0f}% |"
            ),
            f"| Zero-Collision Rate | {report.zero_collision_rate * 100:.0f}% |",
            f"| Survival Rate | {report.survival_rate * 100:.0f}% |",
            f"| Mean Time-to-Goal | {ttg} |",
            f"| Path Efficiency (`straight / actual`) | {eff} |",
            (
                "| Planner Latency (P50 / P99) | "
                f"{report.plan_p50_ms:.2f} / {report.plan_p99_ms:.2f} ms |"
            ),
        ]
    )

"""Deterministic offline replay harness for OnboardController and AutonomousNavigator.

IMPORTANT: This module MUST NOT import ``mujoco`` or ``jax``. Replays run purely
in-process from recorded ``.jsonl.gz`` bag timestamps with zero wall-clock or
ZeroMQ nondeterminism, suitable for CI regression checks.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from robot_dog.config import (
    ACTION_DIM,
    CONTROL_DT,
    DEFAULT_JOINT_ANGLES,
    DEFAULT_KD,
    DEFAULT_KP,
    MAX_TILT_RAD,
    NUM_JOINTS,
    OPERATOR_TIMEOUT_S,
    POLICY_DECIMATION,
    RECOVERY_HOLD_TICKS,
    RECOVERY_MAX_DURATION_S,
    SKILL_HANDOFF_DURATION_S,
)
from robot_dog.estimator import ObsHistoryBuffer, StateEstimator
from robot_dog.navigator import (
    LocalOccupancyGrid,
    astar_plan,
    dwa_select_velocity,
    select_lookahead,
)
from robot_dog.policy import OnnxPolicy, action_to_target_pos
from robot_dog.protocol import MotorCommand, PerceptionFrame, SensorState, VelocityCommand
from robot_dog.recorder import iter_bag_records
from robot_dog.supervisor import (
    SkillState,
    SkillSupervisor,
    SkillTransition,
    SupervisorConfig,
    TargetSmoother,
)
from robot_dog.training_spec import validate_onnx_metadata


@dataclass(frozen=True)
class ControllerReplayResult:
    """Deterministic offline replay output for ``OnboardController``."""

    bag_path: str
    policy_path: str
    sensor_frames: int
    replayed_motor_commands: tuple[MotorCommand, ...]
    recorded_motor_frames: int
    aligned_comparisons: int
    max_target_diff_rad: float | None
    enable_mismatch_count: int
    skill_transitions: tuple[SkillTransition, ...]
    final_skill_state: str
    recovery_attempts: int
    recovery_successes: int


def replay_controller(
    bag_path: Path | str,
    policy_path: Path | str,
    *,
    recover_policy_path: Path | str | None = None,
    kp: float | None = None,
    kd: float | None = None,
    recover_kp: float | None = None,
    recover_kd: float | None = None,
    ema_alpha: float = 1.0,
    max_tilt_rad: float = MAX_TILT_RAD,
    operator_timeout_s: float = OPERATOR_TIMEOUT_S,
    policy_decimation: int = POLICY_DECIMATION,
    handoff_duration_s: float = SKILL_HANDOFF_DURATION_S,
    max_recovery_s: float = RECOVERY_MAX_DURATION_S,
    recover_hold_ticks: int = RECOVERY_HOLD_TICKS,
) -> ControllerReplayResult:
    """Replay recorded ``sensor`` / ``operator`` / ``nav_cmd`` frames deterministically."""
    if (
        isinstance(policy_decimation, bool)
        or not isinstance(policy_decimation, int)
        or policy_decimation < 1
    ):
        raise ValueError(f"policy_decimation must be an int >= 1, got {policy_decimation!r}")
    pol = OnnxPolicy(policy_path)
    meta_gains = validate_onnx_metadata(
        pol.metadata, expected_obs_dim=pol.obs_dim, expected_skill="locomotion"
    )
    eff_kp = meta_gains.get("kp", DEFAULT_KP) if kp is None else float(kp)
    eff_kd = meta_gains.get("kd", DEFAULT_KD) if kd is None else float(kd)

    rec_pol: OnnxPolicy | None = None
    rec_hist: ObsHistoryBuffer | None = None
    eff_rec_kp, eff_rec_kd = eff_kp, eff_kd
    if recover_policy_path is not None:
        rec_pol = OnnxPolicy(recover_policy_path)
        rec_gains = validate_onnx_metadata(
            rec_pol.metadata, expected_obs_dim=rec_pol.obs_dim, expected_skill="recover"
        )
        rec_hist = ObsHistoryBuffer(history_len=rec_pol.obs_history_len)
        eff_rec_kp = rec_gains.get("kp", eff_kp) if recover_kp is None else float(recover_kp)
        eff_rec_kd = rec_gains.get("kd", eff_kd) if recover_kd is None else float(recover_kd)

    estimator = StateEstimator(ema_alpha=ema_alpha, max_tilt_rad=max_tilt_rad)
    trot_hist = ObsHistoryBuffer(history_len=pol.obs_history_len)
    handoff_ticks = max(0, round(handoff_duration_s / CONTROL_DT))
    supervisor = SkillSupervisor(
        SupervisorConfig(
            has_recovery_policy=rec_pol is not None,
            fall_tilt_rad=max_tilt_rad,
            recover_hold_ticks=recover_hold_ticks,
            max_recovery_s=max_recovery_s,
            handoff_ticks=handoff_ticks,
        )
    )
    smoother = TargetSmoother(handoff_ticks=handoff_ticks)

    active_kp, active_kd = eff_kp, eff_kd
    last_action = np.zeros(ACTION_DIM, dtype=np.float32)
    target_pos: tuple[float, ...] = DEFAULT_JOINT_ANGLES
    last_out_target: tuple[float, ...] = DEFAULT_JOINT_ANGLES
    last_out_kp, last_out_kd = eff_kp, eff_kd
    zero_ff = (0.0,) * NUM_JOINTS

    emergency_stop = False
    op_cmd_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    last_op_seq: int | None = None
    last_op_time: float | None = None
    nav_cmd_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    last_nav_seq: int | None = None
    last_nav_time: float | None = None
    last_nav_ts: float | None = None

    last_sensor_seq: int | None = None
    force_policy = True
    control_ticks = 0
    motor_seq = 0
    sensor_frames = 0
    recorded_motors: dict[int, MotorCommand] = {}
    replayed_motors: list[MotorCommand] = []

    for rec in iter_bag_records(bag_path):
        now = rec.recv_mono
        if rec.topic == "motor":
            try:
                m = MotorCommand.from_bytes(rec.raw_bytes)
                recorded_motors[m.seq] = m
            except ValueError:
                pass
            continue

        if rec.topic == "operator":
            try:
                cmd = VelocityCommand.from_bytes(rec.raw_bytes)
            except ValueError:
                continue
            op_stale = last_op_time is None or (now - last_op_time) > operator_timeout_s
            if last_op_seq is not None and not op_stale and cmd.seq <= last_op_seq:
                continue
            if cmd.emergency_stop:
                emergency_stop = True
            op_cmd_vel = (cmd.vx, cmd.vy, cmd.yaw_rate)
            last_op_seq = cmd.seq
            last_op_time = now
            continue

        if rec.topic == "nav_cmd":
            try:
                ncmd = VelocityCommand.from_bytes(rec.raw_bytes)
            except ValueError:
                continue
            nav_stale = last_nav_time is None or (now - last_nav_time) > operator_timeout_s
            newer_seq = last_nav_seq is None or ncmd.seq > last_nav_seq
            newer_ts = last_nav_ts is None or ncmd.timestamp > last_nav_ts
            if newer_seq or (nav_stale and newer_ts):
                nav_cmd_vel = (ncmd.vx, ncmd.vy, ncmd.yaw_rate)
                last_nav_seq = ncmd.seq
                last_nav_time = now
                last_nav_ts = ncmd.timestamp
            continue

        if rec.topic != "sensor":
            continue

        try:
            sensor = SensorState.from_bytes(rec.raw_bytes)
        except ValueError:
            continue
        if last_sensor_seq is not None and sensor.seq <= last_sensor_seq:
            continue
        last_sensor_seq = sensor.seq
        sensor_frames += 1

        op_active = last_op_time is not None and (now - last_op_time) <= operator_timeout_s
        nav_active = last_nav_time is not None and (now - last_nav_time) <= operator_timeout_s
        cmd_vel = op_cmd_vel if op_active else (nav_cmd_vel if nav_active else (0.0, 0.0, 0.0))

        prev_skill = supervisor.state
        obs_cmd = (0.0, 0.0, 0.0) if prev_skill == SkillState.RECOVER else cmd_vel
        est = estimator.update(sensor, obs_cmd, last_action)
        new_skill, switched = supervisor.update(
            now=now,
            tilt_rad=est.tilt_rad,
            gyro_norm=float(np.linalg.norm(est.gyro)),
            is_fallen=est.is_fallen,
            cmd_vel=cmd_vel,
            emergency_stop=emergency_stop,
        )
        safe = new_skill != SkillState.ESTOP

        if switched:
            if new_skill == SkillState.RECOVER:
                smoother.start_blend(last_out_target, last_out_kp, last_out_kd)
                if rec_hist is not None:
                    rec_hist.reset()
                last_action = np.zeros(ACTION_DIM, dtype=np.float32)
                active_kp, active_kd = eff_rec_kp, eff_rec_kd
                force_policy = True
                active_obs = est.obs.copy()
                active_obs[6:9] = (0.0, 0.0, 0.0)
                active_obs[9 + 2 * NUM_JOINTS :] = 0.0
            elif prev_skill == SkillState.RECOVER:
                smoother.start_blend(last_out_target, last_out_kp, last_out_kd)
                trot_hist.reset()
                last_action = np.zeros(ACTION_DIM, dtype=np.float32)
                active_kp, active_kd = eff_kp, eff_kd
                force_policy = True
                active_obs = est.obs.copy()
                active_obs[6:9] = cmd_vel
                active_obs[9 + 2 * NUM_JOINTS :] = 0.0
            else:
                estimator.reset()
                trot_hist.reset()
                smoother.reset()
                last_action = np.zeros(ACTION_DIM, dtype=np.float32)
                target_pos = DEFAULT_JOINT_ANGLES
                active_kp, active_kd = eff_kp, eff_kd
                force_policy = True
                active_obs = estimator.update(sensor, cmd_vel, last_action).obs
        else:
            active_obs = est.obs

        if safe and (force_policy or control_ticks % policy_decimation == 0):
            if new_skill == SkillState.RECOVER and rec_pol is not None and rec_hist is not None:
                active_pol, active_hist = rec_pol, rec_hist
            else:
                active_pol, active_hist = pol, trot_hist
            last_action = active_pol.infer(active_hist.push(active_obs))
            target_pos = action_to_target_pos(
                last_action,
                action_scale=active_pol.action_scale,
                action_clip=active_pol.action_clip,
            )
            force_policy = False

        out_target, out_kp, out_kd = (
            smoother.apply(target_pos, active_kp, active_kd)
            if safe
            else (target_pos, active_kp, active_kd)
        )
        last_out_target = out_target
        last_out_kp, last_out_kd = out_kp, out_kd

        replayed_motors.append(
            MotorCommand(
                seq=motor_seq,
                timestamp=now,
                target_pos=out_target,
                kp=(out_kp,) * NUM_JOINTS,
                kd=(out_kd,) * NUM_JOINTS,
                torque_ff=zero_ff,
                enable=safe,
            )
        )
        motor_seq += 1
        control_ticks += 1

    aligned = 0
    max_diff: float | None = None
    enable_mismatch = 0
    seq_offset = min(recorded_motors) if (recorded_motors and 0 not in recorded_motors) else 0
    for cmd in replayed_motors:
        rec_cmd = recorded_motors.get(cmd.seq + seq_offset)
        if rec_cmd is None:
            continue
        aligned += 1
        diffs = [abs(a - b) for a, b in zip(cmd.target_pos, rec_cmd.target_pos, strict=True)]
        if not all(math.isfinite(d) for d in diffs):
            raise ValueError(f"Non-finite target_pos diff at seq={cmd.seq}")
        diff = max(diffs)
        max_diff = diff if max_diff is None else max(max_diff, diff)
        if cmd.enable != rec_cmd.enable:
            enable_mismatch += 1

    return ControllerReplayResult(
        bag_path=str(bag_path),
        policy_path=str(policy_path),
        sensor_frames=sensor_frames,
        replayed_motor_commands=tuple(replayed_motors),
        recorded_motor_frames=len(recorded_motors),
        aligned_comparisons=aligned,
        max_target_diff_rad=max_diff,
        enable_mismatch_count=enable_mismatch,
        skill_transitions=supervisor.transitions,
        final_skill_state=supervisor.state.value,
        recovery_attempts=supervisor.recovery_attempts,
        recovery_successes=supervisor.recovery_successes,
    )


@dataclass(frozen=True)
class NavigatorReplayResult:
    """Deterministic offline replay output for ``AutonomousNavigator``."""

    bag_path: str
    perception_frames: int
    replayed_commands: tuple[VelocityCommand, ...]
    recorded_nav_frames: int
    aligned_comparisons: int
    max_vel_diff: float | None
    goal_reached: bool
    waypoints_completed: int
    trajectory_xy: tuple[tuple[float, float], ...]
    obstacle_points_xy: tuple[tuple[float, float], ...]
    mean_plan_ms: float
    p99_plan_ms: float


def replay_navigator(
    bag_path: Path | str,
    *,
    waypoints: tuple[tuple[float, float], ...] = ((5.0, 0.0),),
    goal_tolerance_m: float = 0.45,
    inflation_radius_m: float = 0.36,
    soft_radius_m: float = 0.70,
    hard_clearance_m: float = 0.34,
    lookahead_m: float = 0.85,
) -> NavigatorReplayResult:
    """Replay recorded ``perception`` frames deterministically through ``A*`` + ``DWA``."""
    if not waypoints:
        raise ValueError("waypoints must be non-empty")
    grid = LocalOccupancyGrid()
    wp_idx = 0
    goal_reached = False
    prev_cmd: tuple[float, float, float] = (0.0, 0.0, 0.0)
    last_perc_seq: int | None = None
    cmd_seq = 0
    recorded_nav: dict[int, VelocityCommand] = {}
    replayed_cmds: list[VelocityCommand] = []
    traj: list[tuple[float, float]] = []
    plan_ms: list[float] = []

    for rec in iter_bag_records(bag_path):
        if rec.topic == "nav_cmd":
            try:
                ncmd = VelocityCommand.from_bytes(rec.raw_bytes)
                recorded_nav[ncmd.seq] = ncmd
            except ValueError:
                pass
            continue
        if rec.topic != "perception":
            continue
        try:
            frame = PerceptionFrame.from_bytes(rec.raw_bytes)
        except ValueError:
            continue
        if last_perc_seq is not None and frame.seq <= last_perc_seq:
            continue
        last_perc_seq = frame.seq
        traj.append(frame.pose_xy)

        t0 = time.perf_counter()
        if goal_reached:
            vel = (0.0, 0.0, 0.0)
        else:
            hit_pts = grid.update_scan(frame)
            occ_pts = grid.occupied_world_points(near_xy=frame.pose_xy, radius_m=2.6)
            obs_pts = (
                np.vstack((hit_pts, occ_pts))
                if (hit_pts.shape[0] > 0 and occ_pts.shape[0] > 0)
                else (hit_pts if hit_pts.shape[0] > 0 else occ_pts)
            )
            costmap = grid.build_costmap(
                inflation_radius_m=inflation_radius_m,
                soft_radius_m=soft_radius_m,
            )
            goal = waypoints[min(wp_idx, len(waypoints) - 1)]
            if math.hypot(goal[0] - frame.pose_xy[0], goal[1] - frame.pose_xy[1]) <= (
                goal_tolerance_m
            ):
                if wp_idx + 1 < len(waypoints):
                    wp_idx += 1
                    goal = waypoints[wp_idx]
                else:
                    goal_reached = True

            if goal_reached:
                vel = (0.0, 0.0, 0.0)
            else:
                path = astar_plan(grid, costmap, frame.pose_xy, goal)
                if not path:
                    vel = (0.0, 0.0, 0.0)
                else:
                    lookahead = select_lookahead(path, frame.pose_xy, goal, lookahead_m)
                    vel = dwa_select_velocity(
                        frame.pose_xy,
                        frame.pose_yaw,
                        prev_cmd,
                        lookahead,
                        goal,
                        obs_pts,
                        hard_clearance_m=hard_clearance_m,
                        goal_tolerance_m=goal_tolerance_m,
                    )
        prev_cmd = vel
        replayed_cmds.append(
            VelocityCommand(
                seq=cmd_seq,
                timestamp=rec.recv_mono,
                vx=vel[0],
                vy=vel[1],
                yaw_rate=vel[2],
                emergency_stop=False,
            )
        )
        cmd_seq += 1
        plan_ms.append((time.perf_counter() - t0) * 1000.0)

    aligned = 0
    max_vel_diff: float | None = None
    nav_offset = min(recorded_nav) if (recorded_nav and 0 not in recorded_nav) else 0
    for cmd in replayed_cmds:
        rc = recorded_nav.get(cmd.seq + nav_offset)
        if rc is None:
            continue
        aligned += 1
        diffs = (
            abs(cmd.vx - rc.vx),
            abs(cmd.vy - rc.vy),
            abs(cmd.yaw_rate - rc.yaw_rate),
        )
        if not all(math.isfinite(d) for d in diffs):
            raise ValueError(f"Non-finite velocity diff at seq={cmd.seq}")
        diff = max(diffs)
        max_vel_diff = diff if max_vel_diff is None else max(max_vel_diff, diff)

    occ_world = grid.occupied_world_points()
    obs_tuples = tuple((float(p[0]), float(p[1])) for p in occ_world)
    return NavigatorReplayResult(
        bag_path=str(bag_path),
        perception_frames=len(traj),
        replayed_commands=tuple(replayed_cmds),
        recorded_nav_frames=len(recorded_nav),
        aligned_comparisons=aligned,
        max_vel_diff=max_vel_diff,
        goal_reached=goal_reached,
        waypoints_completed=len(waypoints) if goal_reached else wp_idx,
        trajectory_xy=tuple(traj),
        obstacle_points_xy=obs_tuples,
        mean_plan_ms=float(np.mean(plan_ms)) if plan_ms else 0.0,
        p99_plan_ms=float(np.percentile(plan_ms, 99)) if plan_ms else 0.0,
    )


def _checked_tuple_max_diff(
    label: str, a: tuple[float, ...], b: tuple[float, ...], seq: int
) -> float:
    max_d = 0.0
    for x, y in zip(a, b, strict=True):
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"Non-finite {label} value at seq={seq}")
        d = abs(x - y)
        if not math.isfinite(d):
            raise ValueError(f"Non-finite {label} diff at seq={seq}")
        if d > max_d:
            max_d = d
    return max_d


def verify_controller_determinism(a: ControllerReplayResult, b: ControllerReplayResult) -> float:
    """Return max actuator command diff across two replays (0.0 == bit-identical)."""
    if len(a.replayed_motor_commands) != len(b.replayed_motor_commands):
        raise ValueError("Replay command counts differ")
    max_diff = 0.0
    for ca, cb in zip(a.replayed_motor_commands, b.replayed_motor_commands, strict=True):
        if ca.enable != cb.enable:
            raise ValueError(f"Enable mismatch at seq={ca.seq}")
        diff = max(
            _checked_tuple_max_diff("target_pos", ca.target_pos, cb.target_pos, ca.seq),
            _checked_tuple_max_diff("kp", ca.kp, cb.kp, ca.seq),
            _checked_tuple_max_diff("kd", ca.kd, cb.kd, ca.seq),
            _checked_tuple_max_diff("torque_ff", ca.torque_ff, cb.torque_ff, ca.seq),
        )
        if diff > max_diff:
            max_diff = diff
    return max_diff


def verify_navigator_determinism(a: NavigatorReplayResult, b: NavigatorReplayResult) -> float:
    """Return max velocity-command difference across two replays (0.0 == bit-identical)."""
    if len(a.replayed_commands) != len(b.replayed_commands):
        raise ValueError("Navigator replay command counts differ")
    max_diff = 0.0
    for ca, cb in zip(a.replayed_commands, b.replayed_commands, strict=True):
        vals = (ca.vx, cb.vx, ca.vy, cb.vy, ca.yaw_rate, cb.yaw_rate)
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"Non-finite velocity command at seq={ca.seq}")
        diff = max(abs(ca.vx - cb.vx), abs(ca.vy - cb.vy), abs(ca.yaw_rate - cb.yaw_rate))
        if not math.isfinite(diff):
            raise ValueError(f"Non-finite velocity diff at seq={ca.seq}")
        if diff > max_diff:
            max_diff = diff
    return max_diff

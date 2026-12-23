"""Vectorized MuJoCo MJX + Brax PPO environment for Unitree Go2 (Colab T4 GPU).

NOTE: This module runs on Google Colab (requires ``jax``, ``flax``, ``brax``,
and ``mujoco.mjx``). It is never imported by the local macOS SITL runtime.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import flax.linen as linen
import jax
import jax.numpy as jp
import mujoco
from brax.envs.base import Env, State
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo_train
from mujoco import mjx

from robot_dog.config import GO2_MJX_SCENE_XML, MAX_TILT_RAD, OBS_DIM
from robot_dog.mjx_align import MjxIndexMap, configure_mjx_model
from robot_dog.training_spec import TrainingSpec


def _quat_inv_rotate(q: jax.Array, v: jax.Array) -> jax.Array:
    """Rotate world-frame vector ``v`` into the body frame defined by ``q=(w,x,y,z)``."""
    q_norm = jp.maximum(jp.linalg.norm(q), 1e-8)
    w = q[0] / q_norm
    xyz = q[1:4] / q_norm
    t = 2.0 * jp.cross(xyz, v)
    return v - w * t + jp.cross(xyz, t)


def _quat_to_projected_gravity(q: jax.Array) -> jax.Array:
    """Project unit world gravity ``(0, 0, -1)`` into body frame (matches StateEstimator)."""
    return _quat_inv_rotate(q, jp.array([0.0, 0.0, -1.0], dtype=jp.float32))


def _sample_command(rng: jax.Array) -> jax.Array:
    """Sample body-frame velocity target ``(vx, vy, yaw_rate)`` biased toward active trotting."""
    rng_mode, rng_vx, rng_vy, rng_yaw, rng_fwd = jax.random.split(rng, 5)
    mode = jax.random.uniform(rng_mode, ())
    is_stand = mode < 0.15
    is_forward = (mode >= 0.15) & (mode < 0.575)

    # Forward-focused trotting regime (high speed clarity)
    fwd_vx = jax.random.uniform(rng_vx, (), minval=0.4, maxval=1.2)
    fwd_vy = jax.random.uniform(rng_vy, (), minval=-0.2, maxval=0.2)
    fwd_yaw = jax.random.uniform(rng_yaw, (), minval=-0.4, maxval=0.4)
    fwd_cmd = jp.array([fwd_vx, fwd_vy, fwd_yaw])

    # Omnidirectional trotting regime with minimum-speed enforcement
    omni_vx = jax.random.uniform(rng_fwd, (), minval=-0.6, maxval=1.2)
    omni_vy = jax.random.uniform(rng_vy, (), minval=-0.45, maxval=0.45)
    omni_yaw = jax.random.uniform(rng_yaw, (), minval=-0.9, maxval=0.9)
    omni_raw = jp.array([omni_vx, omni_vy, omni_yaw])
    lin_norm = jp.linalg.norm(omni_raw[:2])
    omni_vx_safe = jp.where((lin_norm < 0.25) & (jp.abs(omni_yaw) < 0.35), 0.5, omni_vx)
    omni_cmd = jp.array([omni_vx_safe, omni_vy, omni_yaw])

    active_cmd = jp.where(is_forward, fwd_cmd, omni_cmd)
    return jp.where(is_stand, jp.zeros(3, dtype=jp.float32), active_cmd)


class Go2LocomotionEnv(Env):
    """Blind proprioceptive Unitree Go2 locomotion environment aligned with local SITL."""

    def __init__(
        self,
        spec: TrainingSpec | None = None,
        *,
        episode_length: int = 1000,
    ) -> None:
        self.spec = spec if spec is not None else TrainingSpec()
        self.episode_length = episode_length

        mj_model = mujoco.MjModel.from_xml_path(str(GO2_MJX_SCENE_XML))
        self.idx_map: MjxIndexMap = configure_mjx_model(mj_model, self.spec)

        # Improve float32 MJX contact stability and T4 speed: use condim=3 sliding friction
        # on floor/feet. Empirically iterations=2 / ls_iterations=5 is the T4 sweet spot:
        # faster than 4/8 while avoiding the mushy contacts seen at iterations=1.
        for gid in (self.idx_map.floor_geom_id, *self.idx_map.foot_geom_ids):
            mj_model.geom_condim[gid] = 3
        mj_model.opt.iterations = 2
        mj_model.opt.ls_iterations = 5

        key_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if key_id >= 0:
            init_qpos = jp.array(mj_model.key_qpos[key_id], dtype=jp.float32)
        else:
            init_qpos = jp.zeros(mj_model.nq, dtype=jp.float32).at[2].set(0.27).at[3].set(1.0)
        self._init_qpos = init_qpos
        self._default_q = jp.array(self.spec.default_joint_angles, dtype=jp.float32)
        self._qpos_adrs = jp.array(self.idx_map.qpos_adrs, dtype=jp.int32)
        self._dof_adrs = jp.array(self.idx_map.dof_adrs, dtype=jp.int32)
        self._actuator_ids = jp.array(self.idx_map.actuator_ids, dtype=jp.int32)
        self._foot_geom_ids = jp.array(self.idx_map.foot_geom_ids, dtype=jp.int32)
        self._foot_radius = float(mj_model.geom_size[self.idx_map.foot_geom_ids[0], 0])
        self._hip_indices = jp.array([0, 3, 6, 9], dtype=jp.int32)
        self._history_len = self.spec.obs_history_len

        self.sys = mjx.put_model(mj_model)
        self._substeps = self.spec.physics_substeps

    @property
    def dt(self) -> float:
        return self.spec.policy_dt

    @property
    def observation_size(self) -> int:
        return self.spec.obs_dim

    @property
    def action_size(self) -> int:
        return self.spec.action_dim

    @property
    def backend(self) -> str:
        return "mjx"

    def _compute_obs(
        self,
        data: mjx.Data,
        cmd: jax.Array,
        last_action: jax.Array,
        rng: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        # Post-step qpos/qvel are already at t + policy_dt (verified exact match to IMU site).
        q_base = data.qpos[3:7]
        gyro = data.qvel[3:6]
        proj_g = _quat_to_projected_gravity(q_base)
        q_rel = data.qpos[self._qpos_adrs] - self._default_q
        dq = data.qvel[self._dof_adrs]

        if self.spec.enable_domain_randomization:
            r1, r2, r3, r4 = jax.random.split(rng, 4)
            gyro = gyro + jax.random.normal(r1, gyro.shape) * 0.02
            proj_g = proj_g + jax.random.normal(r2, proj_g.shape) * 0.01
            q_rel = q_rel + jax.random.normal(r3, q_rel.shape) * 0.005
            dq = dq + jax.random.normal(r4, dq.shape) * 0.05

        obs = jp.concatenate([gyro, proj_g, cmd, q_rel, dq, last_action])
        return obs, proj_g

    def reset(self, rng: jax.Array) -> State:
        rng, rng_cmd, rng_pose, rng_obs = jax.random.split(rng, 4)
        qpos = self._init_qpos.at[self._qpos_adrs].set(self._default_q)
        if self.spec.enable_domain_randomization:
            qpos = qpos.at[self._qpos_adrs].add(
                jax.random.uniform(rng_pose, (self.spec.action_dim,), minval=-0.05, maxval=0.05)
            )
        qvel = jp.zeros(self.sys.nv, dtype=jp.float32)
        ctrl = jp.zeros(self.sys.nu, dtype=jp.float32).at[self._actuator_ids].set(
            self._default_q
        )

        data = mjx.make_data(self.sys).replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
        data = mjx.forward(self.sys, data)

        cmd = _sample_command(rng_cmd)
        last_action = jp.zeros(self.spec.action_dim, dtype=jp.float32)
        frame_obs, _ = self._compute_obs(data, cmd, last_action, rng_obs)
        obs = jp.tile(frame_obs, (self._history_len,))
        init_foot_xy = data.geom_xpos[self._foot_geom_ids, :2]

        info = {
            "rng": rng,
            "cmd": cmd,
            "init_cmd": cmd,
            "last_action": last_action,
            "obs_history": obs,
            "init_obs_history": obs,
            "air_time": jp.zeros(4, dtype=jp.float32),
            "foot_xy": init_foot_xy,
            "init_foot_xy": init_foot_xy,
            "step": jp.array(0, dtype=jp.int32),
        }
        metrics = {
            "tracking_lin": jp.array(0.0),
            "tracking_yaw": jp.array(0.0),
            "lin_vel_err": jp.array(0.0),
            "yaw_vel_err": jp.array(0.0),
            "forward_vel": jp.array(0.0),
            "air_time_mean": jp.array(0.0),
            "torque_sq": jp.array(0.0),
            "base_height": data.qpos[2],
        }
        return State(data, obs, jp.array(0.0), jp.array(0.0), metrics, info)

    def step(self, state: State, action: jax.Array) -> State:
        # Brax AutoResetWrapper clears state.done before calling step() and preserves info;
        # EpisodeWrapper tracks episode progress in info["steps"] (resetting it to 0 on reset).
        # Clear our per-episode info fields whenever a fresh episode begins.
        was_reset = (state.done > 0.5) | (state.info.get("steps", jp.array(1)) == 0)
        prev_step = jp.where(was_reset, jp.array(0, dtype=jp.int32), state.info["step"])
        prev_last_action = jp.where(
            was_reset, jp.zeros_like(state.info["last_action"]), state.info["last_action"]
        )
        prev_cmd = jp.where(was_reset, state.info["init_cmd"], state.info["cmd"])
        prev_hist = jp.where(
            was_reset, state.info["init_obs_history"], state.info["obs_history"]
        )
        prev_air_time = jp.where(
            was_reset, jp.zeros(4, dtype=jp.float32), state.info["air_time"]
        )
        prev_foot_xy = jp.where(
            was_reset, state.info["init_foot_xy"], state.info["foot_xy"]
        )

        rng, rng_cmd, rng_push, rng_obs = jax.random.split(state.info["rng"], 4)
        step_idx = prev_step + 1

        # Match export_brax_ppo_to_onnx: NormalTanhDistribution outputs (-1, 1),
        # scaled by action_clip (2.0) -> (-2, 2), then * action_scale (0.25) -> ±0.5 rad.
        raw_action = (
            self.spec.action_clip * action
            if self.spec.output_tanh
            else jp.clip(action, -self.spec.action_clip, self.spec.action_clip)
        )
        delayed_targets = self._default_q + self.spec.action_scale * prev_last_action
        fresh_targets = self._default_q + self.spec.action_scale * raw_action

        data = state.pipeline_state
        # Random lateral velocity shove during DR training (every ~5 s on average).
        if self.spec.enable_domain_randomization:
            r_prob, r_vx, r_vy = jax.random.split(rng_push, 3)
            do_push = jax.random.uniform(r_prob, ()) < (self.spec.policy_dt / 5.0)
            lo_p, hi_p = self.spec.push_vel_range
            dv = jp.array(
                [
                    jax.random.uniform(r_vx, (), minval=lo_p, maxval=hi_p),
                    jax.random.uniform(r_vy, (), minval=lo_p, maxval=hi_p),
                ]
            )
            data = data.replace(qvel=data.qvel.at[:2].add(jp.where(do_push, dv, jp.zeros(2))))

        # Single unified lax.scan avoids compiling mjx.step twice plus an extra mjx.forward.
        # During DR, substep 0 uses prev_last_action (4 ms delay ~ 2 ms SITL sensor lag).
        fresh_seq = jp.broadcast_to(fresh_targets, (self._substeps, self.spec.action_dim))
        if self.spec.enable_domain_randomization and self._substeps > 1:
            ctrl_seq = fresh_seq.at[0].set(delayed_targets)
        else:
            ctrl_seq = fresh_seq

        def _substep(d: mjx.Data, target: jax.Array) -> tuple[mjx.Data, None]:
            d = d.replace(ctrl=d.ctrl.at[self._actuator_ids].set(target))
            return mjx.step(self.sys, d), None

        data, _ = jax.lax.scan(_substep, data, ctrl_seq)

        # Resample velocity command every 250 policy steps (5.0 s).
        resample = (step_idx % 250) == 0
        cmd = jp.where(resample, _sample_command(rng_cmd), prev_cmd)

        frame_obs, proj_g = self._compute_obs(data, cmd, raw_action, rng_obs)
        if self._history_len > 1:
            obs = jp.concatenate([frame_obs, prev_hist[:-OBS_DIM]])
        else:
            obs = frame_obs

        # Body-frame base linear/angular velocity directly from post-step qpos/qvel.
        local_linvel = _quat_inv_rotate(data.qpos[3:7], data.qvel[:3])
        local_angvel = data.qvel[3:6]

        lin_err_sq = jp.sum(jp.square(local_linvel[:2] - cmd[:2]))
        yaw_err_sq = jp.square(local_angvel[2] - cmd[2])
        tracking_lin = jp.exp(-lin_err_sq / 0.25)
        tracking_yaw = jp.exp(-yaw_err_sq / 0.25)

        cmd_speed = jp.linalg.norm(cmd[:2])
        is_moving = ((cmd_speed > 0.08) | (jp.abs(cmd[2]) > 0.1)).astype(jp.float32)
        is_stand_cmd = 1.0 - is_moving

        # Foot contact / air-time / diagonal trot phase / slip metrics (FL, FR, RL, RR order).
        foot_pos = data.geom_xpos[self._foot_geom_ids]
        foot_z = foot_pos[:, 2]
        foot_xy = foot_pos[:, :2]
        in_contact = foot_z < (self._foot_radius + 0.015)
        first_contact = in_contact & (prev_air_time > 0.0)
        rew_air_time = (
            jp.sum(jp.clip(prev_air_time - 0.15, -0.1, 0.35) * first_contact.astype(jp.float32))
            * is_moving
        )
        air_time = jp.where(in_contact, 0.0, prev_air_time + self.spec.policy_dt)

        trot_diag_bonus = (
            (in_contact[0] == in_contact[3])
            & (in_contact[1] == in_contact[2])
            & (in_contact[0] != in_contact[1])
        ).astype(jp.float32) * is_moving

        foot_vel_sq = jp.sum(jp.square((foot_xy - prev_foot_xy) / self.spec.policy_dt), axis=-1)
        feet_slip = jp.where(
            was_reset,
            0.0,
            jp.sum(jp.where(in_contact, jp.minimum(foot_vel_sq, 4.0), 0.0)),
        )

        orientation_pen = jp.sum(jp.square(proj_g[:2]))
        height_pen = jp.square(data.qpos[2] - 0.28)
        z_vel_pen = jp.square(local_linvel[2])
        angvel_xy_pen = jp.sum(jp.square(local_angvel[:2]))
        torque_sq = jp.sum(jp.square(data.actuator_force[self._actuator_ids]))
        action_rate = jp.sum(jp.square(raw_action - prev_last_action))
        q_diff = data.qpos[self._qpos_adrs] - self._default_q
        pose_dev_all = jp.sum(jp.square(q_diff))
        pose_dev_hips = jp.sum(jp.square(q_diff[self._hip_indices]))
        pose_pen = is_stand_cmd * (0.5 * pose_dev_all) + is_moving * (0.15 * pose_dev_hips)
        stand_still_pen = 0.5 * jp.sum(jp.square(local_linvel[:2])) * is_stand_cmd

        has_nan = (
            jp.isnan(data.qpos).any()
            | jp.isnan(data.qvel).any()
            | jp.isnan(obs).any()
            | jp.isinf(data.qvel).any()
            | jp.isinf(data.qpos).any()
        )
        tilt = jp.arccos(jp.clip(-proj_g[2], -1.0, 1.0))
        fallen = (tilt > MAX_TILT_RAD) | (data.qpos[2] < 0.14)
        # Let Brax EpisodeWrapper own episode_length truncation & value bootstrapping.
        done = jp.where(fallen | has_nan, 1.0, 0.0)

        raw_reward = (
            3.0 * tracking_lin
            + 1.5 * tracking_yaw
            + 2.0 * rew_air_time
            + 0.20 * trot_diag_bonus
            - 0.15 * feet_slip
            - 1.5 * orientation_pen
            - 1.0 * height_pen
            - 0.5 * z_vel_pen
            - 0.05 * angvel_xy_pen
            - 1e-4 * torque_sq
            - 0.015 * action_rate
            - pose_pen
            - stand_still_pen
        )
        reward = jp.maximum(raw_reward, 0.0) * self.spec.policy_dt - jp.where(fallen, 2.0, 0.0)

        # Sanitize obs/reward/metrics so a single diverging env cannot poison PPO normalizer.
        obs = jp.where(has_nan, jp.zeros_like(obs), jp.clip(obs, -100.0, 100.0))
        reward = jp.where(has_nan, jp.array(-2.0), reward)
        raw_action_safe = jp.where(has_nan, jp.zeros_like(raw_action), raw_action)
        air_time_safe = jp.where(has_nan, jp.zeros_like(air_time), air_time)
        foot_xy_safe = jp.where(has_nan, prev_foot_xy, foot_xy)

        # Preserve wrapper-owned keys in state.info and state.metrics (Brax scan invariant).
        info = {
            **state.info,
            "rng": rng,
            "cmd": cmd,
            "init_cmd": state.info["init_cmd"],
            "last_action": raw_action_safe,
            "obs_history": obs,
            "init_obs_history": state.info["init_obs_history"],
            "air_time": air_time_safe,
            "foot_xy": foot_xy_safe,
            "init_foot_xy": state.info["init_foot_xy"],
            "step": step_idx,
        }
        metrics = {
            **state.metrics,
            "tracking_lin": jp.nan_to_num(tracking_lin, nan=0.0, posinf=0.0, neginf=0.0),
            "tracking_yaw": jp.nan_to_num(tracking_yaw, nan=0.0, posinf=0.0, neginf=0.0),
            "lin_vel_err": jp.nan_to_num(jp.sqrt(lin_err_sq), nan=0.0, posinf=0.0, neginf=0.0),
            "yaw_vel_err": jp.nan_to_num(jp.sqrt(yaw_err_sq), nan=0.0, posinf=0.0, neginf=0.0),
            "forward_vel": jp.nan_to_num(local_linvel[0], nan=0.0, posinf=0.0, neginf=0.0),
            "air_time_mean": jp.nan_to_num(jp.mean(air_time_safe), nan=0.0, posinf=0.0, neginf=0.0),
            "torque_sq": jp.nan_to_num(torque_sq, nan=0.0, posinf=0.0, neginf=0.0),
            "base_height": jp.nan_to_num(data.qpos[2], nan=0.0, posinf=0.0, neginf=0.0),
        }
        return state.replace(
            pipeline_state=data,
            obs=obs,
            reward=reward,
            done=done,
            metrics=metrics,
            info=info,
        )


def make_domain_randomization_fn(
    idx_map: MjxIndexMap,
    spec: TrainingSpec,
) -> Callable[[mjx.Model, jax.Array], tuple[mjx.Model, mjx.Model]]:
    """Return a Brax-compatible ``randomization_fn`` randomizing floor+feet friction, mass & PD."""
    friction_geom_ids = jp.array([idx_map.floor_geom_id, *idx_map.foot_geom_ids], dtype=jp.int32)
    act_ids = jp.array(idx_map.actuator_ids, dtype=jp.int32)

    def randomization_fn(
        model: mjx.Model,
        rng: jax.Array,
    ) -> tuple[mjx.Model, mjx.Model]:
        def rand_env(
            key: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            r_fric, r_mass, r_kp, r_kd = jax.random.split(key, 4)
            mu = jax.random.uniform(
                r_fric, (), minval=spec.friction_range[0], maxval=spec.friction_range[1]
            )
            mass_delta = jax.random.uniform(
                r_mass, (), minval=spec.mass_delta_range[0], maxval=spec.mass_delta_range[1]
            )
            kp_scale = jax.random.uniform(
                r_kp, (), minval=spec.kp_scale_range[0], maxval=spec.kp_scale_range[1]
            )
            kd_scale = jax.random.uniform(
                r_kd, (), minval=spec.kd_scale_range[0], maxval=spec.kd_scale_range[1]
            )

            # Update BOTH floor and priority=1 foot geoms so friction DR physically applies.
            geom_friction = model.geom_friction.at[friction_geom_ids, 0].set(mu)
            old_mass = model.body_mass[idx_map.base_body_id]
            new_mass = jp.maximum(2.0, old_mass + mass_delta)
            mass_ratio = new_mass / old_mass
            body_mass = model.body_mass.at[idx_map.base_body_id].set(new_mass)
            body_inertia = model.body_inertia.at[idx_map.base_body_id].multiply(mass_ratio)

            gainprm = model.actuator_gainprm.at[act_ids, 0].multiply(kp_scale)
            biasprm = model.actuator_biasprm.at[act_ids, 1].multiply(kp_scale)
            biasprm = biasprm.at[act_ids, 2].multiply(kd_scale)
            return geom_friction, body_mass, body_inertia, gainprm, biasprm

        geom_friction, body_mass, body_inertia, gainprm, biasprm = jax.vmap(rand_env)(rng)
        in_axes = jax.tree_util.tree_map(lambda _: None, model)
        in_axes = in_axes.tree_replace(
            {
                "geom_friction": 0,
                "body_mass": 0,
                "body_inertia": 0,
                "actuator_gainprm": 0,
                "actuator_biasprm": 0,
            }
        )
        rand_model = model.tree_replace(
            {
                "geom_friction": geom_friction,
                "body_mass": body_mass,
                "body_inertia": body_inertia,
                "actuator_gainprm": gainprm,
                "actuator_biasprm": biasprm,
            }
        )
        return rand_model, in_axes

    return randomization_fn


def train_go2_ppo(
    spec: TrainingSpec | None = None,
    *,
    num_timesteps: int = 32_000_000,
    num_envs: int = 4096,
    num_evals: int = 7,
    seed: int = 0,
    progress_fn: Callable[[int, dict[str, Any]], None] | None = None,
    policy_params_fn: Callable[..., Any] | None = None,
) -> tuple[Callable[..., Any], Any, dict[str, Any], Go2LocomotionEnv]:
    """Train Go2 locomotion PPO in MJX using exact ``TrainingSpec`` architecture."""
    cfg = spec if spec is not None else TrainingSpec.trotting()
    env = Go2LocomotionEnv(cfg)
    network_factory = functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=cfg.hidden_dims,
        value_hidden_layer_sizes=(256, 256, 128),
        activation=linen.tanh,
    )
    randomization_fn = (
        make_domain_randomization_fn(env.idx_map, cfg)
        if cfg.enable_domain_randomization
        else None
    )

    extra_kwargs: dict[str, Any] = {}
    if policy_params_fn is not None:
        extra_kwargs["policy_params_fn"] = policy_params_fn

    make_inference_fn, params, metrics = ppo_train.train(
        environment=env,
        num_timesteps=num_timesteps,
        num_evals=num_evals,
        num_eval_envs=128,
        deterministic_eval=True,
        reward_scaling=1.0,
        episode_length=env.episode_length,
        normalize_observations=True,
        action_repeat=1,
        unroll_length=20,
        num_minibatches=32,
        num_updates_per_batch=4,
        discounting=0.97,
        learning_rate=3e-4,
        entropy_cost=1e-2,
        clipping_epsilon=0.2,
        max_grad_norm=1.0,
        num_envs=num_envs,
        batch_size=512,
        seed=seed,
        network_factory=network_factory,
        randomization_fn=randomization_fn,
        progress_fn=progress_fn,
        **extra_kwargs,
    )
    return make_inference_fn, params, metrics, env

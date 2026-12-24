"""Vectorized MuJoCo MJX + Brax PPO fall-recovery ('get-up') environment (Colab T4 GPU).

NOTE: This module runs on Google Colab (requires ``jax``, ``flax``, ``brax``,
and ``mujoco.mjx``). It is never imported by the local macOS SITL runtime.
"""

from __future__ import annotations

import functools
import math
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

from robot_dog.config import GO2_MJX_SCENE_XML, OBS_DIM, RECOVERY_UPRIGHT_TILT_RAD
from robot_dog.mjx_align import MjxIndexMap, configure_mjx_model
from robot_dog.training_spec import TrainingSpec
from training.go2_mjx_env import (
    _quat_to_projected_gravity,
    make_domain_randomization_fn,
)


def _euler_to_quat(roll: jax.Array, pitch: jax.Array, yaw: jax.Array) -> jax.Array:
    """Convert ZYX Euler angles (radians) to unit quaternion ``(w, x, y, z)``."""
    cr = jp.cos(0.5 * roll)
    sr = jp.sin(0.5 * roll)
    cp = jp.cos(0.5 * pitch)
    sp = jp.sin(0.5 * pitch)
    cy = jp.cos(0.5 * yaw)
    sy = jp.sin(0.5 * yaw)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    q = jp.array([w, x, y, z], dtype=jp.float32)
    return q / jp.maximum(jp.linalg.norm(q), 1e-8)


class Go2RecoveryEnv(Env):
    """Fall-recovery ('get-up') MJX environment spawned from side/supine/prone falls."""

    def __init__(
        self,
        spec: TrainingSpec | None = None,
        *,
        episode_length: int = 300,
    ) -> None:
        self.spec = spec if spec is not None else TrainingSpec.recovery()
        if self.spec.skill != "recover":
            raise ValueError(f"Go2RecoveryEnv requires skill='recover', got {self.spec.skill!r}")
        self.episode_length = episode_length

        mj_model = mujoco.MjModel.from_xml_path(str(GO2_MJX_SCENE_XML))
        self.idx_map: MjxIndexMap = configure_mjx_model(mj_model, self.spec)

        # Match locomotion MJX contact tuning (iterations=2, ls_iterations=5, condim=3).
        for gid in (self.idx_map.floor_geom_id, *self.idx_map.foot_geom_ids):
            mj_model.geom_condim[gid] = 3
        mj_model.opt.iterations = 2
        mj_model.opt.ls_iterations = 5

        self._default_q = jp.array(self.spec.default_joint_angles, dtype=jp.float32)
        self._qpos_adrs = jp.array(self.idx_map.qpos_adrs, dtype=jp.int32)
        self._dof_adrs = jp.array(self.idx_map.dof_adrs, dtype=jp.int32)
        self._actuator_ids = jp.array(self.idx_map.actuator_ids, dtype=jp.int32)

        joint_lo = []
        joint_hi = []
        for aid in self.idx_map.actuator_ids:
            jid = int(mj_model.actuator_trnid[int(aid), 0])
            joint_lo.append(float(mj_model.jnt_range[jid, 0]))
            joint_hi.append(float(mj_model.jnt_range[jid, 1]))
        self._joint_lo = jp.array(joint_lo, dtype=jp.float32)
        self._joint_hi = jp.array(joint_hi, dtype=jp.float32)
        self._history_len = self.spec.obs_history_len
        self._substeps = self.spec.physics_substeps
        self._zero_cmd = jp.zeros(3, dtype=jp.float32)

        self.sys = mjx.put_model(mj_model)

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
        last_action: jax.Array,
        rng: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        q_base = data.qpos[3:7]
        gyro = data.qvel[3:6]
        true_proj_g = _quat_to_projected_gravity(q_base)
        proj_g_obs = true_proj_g
        q_rel = data.qpos[self._qpos_adrs] - self._default_q
        dq = data.qvel[self._dof_adrs]

        if self.spec.enable_domain_randomization:
            r1, r2, r3, r4 = jax.random.split(rng, 4)
            gyro = gyro + jax.random.normal(r1, gyro.shape) * 0.02
            proj_g_obs = proj_g_obs + jax.random.normal(r2, proj_g_obs.shape) * 0.01
            q_rel = q_rel + jax.random.normal(r3, q_rel.shape) * 0.005
            dq = dq + jax.random.normal(r4, dq.shape) * 0.05

        obs = jp.concatenate([gyro, proj_g_obs, self._zero_cmd, q_rel, dq, last_action])
        return obs, true_proj_g

    def reset(self, rng: jax.Array) -> State:
        rng, r_mode, r_sign, r_roll, r_pitch, r_yaw, r_z, r_j, r_obs = jax.random.split(rng, 9)
        mode = jax.random.uniform(r_mode, ())
        sign = jp.where(jax.random.uniform(r_sign, ()) < 0.5, -1.0, 1.0)

        # 50% lateral side-fall, 30% supine upside-down, 20% collapsed prone.
        side_roll = sign * jax.random.uniform(r_roll, (), minval=1.15, maxval=1.85)
        supine_roll = jax.random.uniform(r_roll, (), minval=2.5, maxval=3.78)
        prone_roll = jax.random.uniform(r_roll, (), minval=-0.65, maxval=0.65)
        roll = jp.where(mode < 0.50, side_roll, jp.where(mode < 0.80, supine_roll, prone_roll))
        pitch = jax.random.uniform(r_pitch, (), minval=-0.4, maxval=0.4)
        yaw = jax.random.uniform(r_yaw, (), minval=-math.pi, maxval=math.pi)
        side_z = jax.random.uniform(r_z, (), minval=0.18, maxval=0.22)
        supine_z = jax.random.uniform(r_z, (), minval=0.16, maxval=0.20)
        prone_z = jax.random.uniform(r_z, (), minval=0.14, maxval=0.18)
        base_z = jp.where(mode < 0.50, side_z, jp.where(mode < 0.80, supine_z, prone_z))

        q_rand = self._default_q + jax.random.uniform(
            r_j, (self.spec.action_dim,), minval=-0.6, maxval=0.6
        )
        q_rand = jp.clip(q_rand, self._joint_lo + 0.05, self._joint_hi - 0.05)

        qpos = jp.zeros(self.sys.nq, dtype=jp.float32)
        qpos = qpos.at[2].set(base_z)
        qpos = qpos.at[3:7].set(_euler_to_quat(roll, pitch, yaw))
        qpos = qpos.at[self._qpos_adrs].set(q_rand)
        qvel = jp.zeros(self.sys.nv, dtype=jp.float32)
        ctrl = jp.zeros(self.sys.nu, dtype=jp.float32).at[self._actuator_ids].set(q_rand)

        data = mjx.make_data(self.sys).replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
        data = mjx.forward(self.sys, data)

        last_action = jp.zeros(self.spec.action_dim, dtype=jp.float32)
        frame_obs, proj_g = self._compute_obs(data, last_action, r_obs)
        obs = jp.tile(frame_obs, (self._history_len,))

        info = {
            "rng": rng,
            "last_action": last_action,
            "obs_history": obs,
            "init_obs_history": obs,
            "upright_cos": -proj_g[2],
            "init_upright_cos": -proj_g[2],
            "step": jp.array(0, dtype=jp.int32),
        }
        metrics = {
            "upright": -proj_g[2],
            "base_height": data.qpos[2],
            "is_recovered": jp.array(0.0),
            "torque_sq": jp.array(0.0),
        }
        return State(data, obs, jp.array(0.0), jp.array(0.0), metrics, info)

    def step(self, state: State, action: jax.Array) -> State:
        was_reset = (state.done > 0.5) | (state.info.get("steps", jp.array(1)) == 0)
        prev_step = jp.where(was_reset, jp.array(0, dtype=jp.int32), state.info["step"])
        prev_last_action = jp.where(
            was_reset, jp.zeros_like(state.info["last_action"]), state.info["last_action"]
        )
        prev_hist = jp.where(
            was_reset, state.info["init_obs_history"], state.info["obs_history"]
        )
        prev_upright_cos = jp.where(
            was_reset, state.info["init_upright_cos"], state.info["upright_cos"]
        )
        rng, rng_obs = jax.random.split(state.info["rng"], 2)
        step_idx = prev_step + 1

        raw_action = (
            self.spec.action_clip * action
            if self.spec.output_tanh
            else jp.clip(action, -self.spec.action_clip, self.spec.action_clip)
        )
        delayed_targets = self._default_q + self.spec.action_scale * prev_last_action
        fresh_targets = self._default_q + self.spec.action_scale * raw_action
        fresh_seq = jp.broadcast_to(fresh_targets, (self._substeps, self.spec.action_dim))
        if self.spec.enable_domain_randomization and self._substeps > 1:
            ctrl_seq = fresh_seq.at[0].set(delayed_targets)
        else:
            ctrl_seq = fresh_seq

        def _substep(d: mjx.Data, target: jax.Array) -> tuple[mjx.Data, None]:
            d = d.replace(ctrl=d.ctrl.at[self._actuator_ids].set(target))
            return mjx.step(self.sys, d), None

        data, _ = jax.lax.scan(_substep, state.pipeline_state, ctrl_seq)

        frame_obs, proj_g = self._compute_obs(data, raw_action, rng_obs)
        if self._history_len > 1:
            obs = jp.concatenate([frame_obs, prev_hist[:-OBS_DIM]])
        else:
            obs = frame_obs

        q_rel = data.qpos[self._qpos_adrs] - self._default_q
        dq = data.qvel[self._dof_adrs]
        base_z = data.qpos[2]
        upright_cos = -proj_g[2]
        tilt = jp.arccos(jp.clip(upright_cos, -1.0, 1.0))

        # Dead-zone-free multi-stage + potential-based shaping: roll upright -> lift -> settle.
        upright_progress = 0.5 * (1.0 + upright_cos)
        delta_upright = jp.where(
            was_reset, 0.0, jp.clip(upright_cos - prev_upright_cos, -0.2, 0.2)
        )
        upright_sharp = jp.exp(-jp.sum(jp.square(proj_g[:2])) / 0.25) * jp.where(
            upright_cos > 0.2, 1.0, 0.0
        )
        upright_gate = jp.clip((upright_cos - 0.5) / 0.5, 0.0, 1.0)
        height_rew = upright_gate * jp.exp(-jp.square(base_z - 0.28) / 0.015)
        stand_gate = upright_gate * jp.clip((base_z - 0.18) / 0.10, 0.0, 1.0)
        pose_rew = stand_gate * jp.exp(-jp.sum(jp.square(q_rel)) / 1.5)
        settle_rew = stand_gate * jp.exp(-jp.sum(jp.square(data.qvel[:6])) / 0.5)

        torque_sq = jp.sum(jp.square(data.actuator_force[self._actuator_ids]))
        action_rate = jp.sum(jp.square(raw_action - prev_last_action))
        dq_pen = jp.sum(jp.square(dq)) * stand_gate

        raw_reward = (
            4.0 * upright_progress
            + 25.0 * delta_upright
            + 4.0 * upright_sharp
            + 6.0 * height_rew
            + 3.0 * pose_rew
            + 2.0 * settle_rew
            - 5e-6 * torque_sq
            - 0.002 * action_rate
            - 0.02 * dq_pen
        )
        reward = raw_reward * self.spec.policy_dt

        has_nan = (
            jp.isnan(data.qpos).any()
            | jp.isnan(data.qvel).any()
            | jp.isnan(obs).any()
            | jp.isinf(data.qpos).any()
            | jp.isinf(data.qvel).any()
            | jp.isinf(obs).any()
            | (~jp.isfinite(reward))
            | (~jp.all(jp.isfinite(data.actuator_force)))
            | (~jp.all(jp.isfinite(raw_action)))
        )
        done = jp.where(has_nan, 1.0, 0.0)
        obs = jp.where(has_nan, jp.zeros_like(obs), jp.clip(obs, -100.0, 100.0))
        reward = jp.where(has_nan, jp.array(-1.0), reward)
        raw_action_safe = jp.where(has_nan, jp.zeros_like(raw_action), raw_action)
        upright_cos_safe = jp.where(has_nan, prev_upright_cos, upright_cos)

        is_recovered = ((tilt < RECOVERY_UPRIGHT_TILT_RAD) & (base_z > 0.21)).astype(jp.float32)

        info = {
            **state.info,
            "rng": rng,
            "last_action": raw_action_safe,
            "obs_history": obs,
            "init_obs_history": state.info["init_obs_history"],
            "upright_cos": upright_cos_safe,
            "init_upright_cos": state.info["init_upright_cos"],
            "step": step_idx,
        }
        metrics = {
            **state.metrics,
            "upright": jp.nan_to_num(upright_cos, nan=0.0, posinf=0.0, neginf=0.0),
            "base_height": jp.nan_to_num(base_z, nan=0.0, posinf=0.0, neginf=0.0),
            "is_recovered": jp.nan_to_num(is_recovered, nan=0.0, posinf=0.0, neginf=0.0),
            "torque_sq": jp.nan_to_num(torque_sq, nan=0.0, posinf=0.0, neginf=0.0),
        }
        return state.replace(
            pipeline_state=data,
            obs=obs,
            reward=reward,
            done=done,
            metrics=metrics,
            info=info,
        )


def train_go2_recovery_ppo(
    spec: TrainingSpec | None = None,
    *,
    num_timesteps: int = 25_000_000,
    num_envs: int = 4096,
    num_evals: int = 7,
    seed: int = 0,
    progress_fn: Callable[[int, dict[str, Any]], None] | None = None,
    policy_params_fn: Callable[..., Any] | None = None,
) -> tuple[Callable[..., Any], Any, dict[str, Any], Go2RecoveryEnv]:
    """Train Go2 fall-recovery PPO in MJX using exact ``TrainingSpec.recovery()``."""
    cfg = spec if spec is not None else TrainingSpec.recovery()
    env = Go2RecoveryEnv(cfg)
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
        discounting=0.98,
        learning_rate=3e-4,
        entropy_cost=2e-2,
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

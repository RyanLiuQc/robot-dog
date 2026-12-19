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

from robot_dog.config import GO2_MJX_SCENE_XML, MAX_TILT_RAD
from robot_dog.mjx_align import MjxIndexMap, configure_mjx_model
from robot_dog.training_spec import TrainingSpec


def _sample_command(rng: jax.Array) -> jax.Array:
    """Sample body-frame velocity target ``(vx, vy, yaw_rate)``."""
    rng_vx, rng_vy, rng_yaw, rng_stop = jax.random.split(rng, 4)
    vx = jax.random.uniform(rng_vx, (), minval=-0.6, maxval=1.0)
    vy = jax.random.uniform(rng_vy, (), minval=-0.4, maxval=0.4)
    yaw = jax.random.uniform(rng_yaw, (), minval=-0.8, maxval=0.8)
    is_stand = jax.random.uniform(rng_stop, ()) < 0.1
    return jp.where(is_stand, jp.zeros(3), jp.array([vx, vy, yaw]))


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
        self._world_g = jp.array([0.0, 0.0, -1.0], dtype=jp.float32)

        self._mjx_model = mjx.put_model(mj_model)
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

    @property
    def sys(self) -> Any:
        return self._mjx_model

    def _compute_obs(
        self,
        data: mjx.Data,
        cmd: jax.Array,
        last_action: jax.Array,
        rng: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        imu_rot = data.site_xmat[self.idx_map.imu_site_id].reshape(3, 3)
        gyro = imu_rot.T @ data.cvel[self.idx_map.base_body_id, :3]
        proj_g = imu_rot.T @ self._world_g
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
        qvel = jp.zeros(self._mjx_model.nv, dtype=jp.float32)
        ctrl = jp.zeros(self._mjx_model.nu, dtype=jp.float32).at[self._actuator_ids].set(
            self._default_q
        )

        data = mjx.make_data(self._mjx_model).replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
        data = mjx.forward(self._mjx_model, data)

        cmd = _sample_command(rng_cmd)
        last_action = jp.zeros(self.spec.action_dim, dtype=jp.float32)
        obs, _ = self._compute_obs(data, cmd, last_action, rng_obs)

        info = {
            "rng": rng,
            "cmd": cmd,
            "last_action": last_action,
            "prev_action": last_action,
            "step": jp.array(0, dtype=jp.int32),
        }
        metrics = {
            "tracking_lin": jp.array(0.0),
            "tracking_yaw": jp.array(0.0),
            "lin_vel_err": jp.array(0.0),
            "yaw_vel_err": jp.array(0.0),
            "torque_sq": jp.array(0.0),
            "base_height": data.qpos[2],
        }
        return State(data, obs, jp.array(0.0), jp.array(0.0), metrics, info)

    def step(self, state: State, action: jax.Array) -> State:
        rng, rng_cmd, rng_push, rng_obs = jax.random.split(state.info["rng"], 4)
        step_idx = state.info["step"] + 1

        # Match export_brax_ppo_to_onnx: NormalTanhDistribution outputs (-1, 1),
        # scaled by action_clip (2.0) -> (-2, 2), then * action_scale (0.25) -> ±0.5 rad.
        raw_action = (
            self.spec.action_clip * action
            if self.spec.output_tanh
            else jp.clip(action, -self.spec.action_clip, self.spec.action_clip)
        )
        applied_action = (
            state.info["prev_action"] if self.spec.enable_domain_randomization else raw_action
        )
        motor_targets = self._default_q + self.spec.action_scale * applied_action

        data = state.pipeline_state
        # Random lateral velocity shove during DR training (every ~3 s on average).
        if self.spec.enable_domain_randomization:
            r_prob, r_vx, r_vy = jax.random.split(rng_push, 3)
            do_push = jax.random.uniform(r_prob, ()) < (self.spec.policy_dt / 3.0)
            lo_p, hi_p = self.spec.push_vel_range
            dv = jp.array(
                [
                    jax.random.uniform(r_vx, (), minval=lo_p, maxval=hi_p),
                    jax.random.uniform(r_vy, (), minval=lo_p, maxval=hi_p),
                ]
            )
            data = data.replace(qvel=data.qvel.at[:2].add(jp.where(do_push, dv, jp.zeros(2))))

        ctrl = data.ctrl.at[self._actuator_ids].set(motor_targets)
        data = data.replace(ctrl=ctrl)

        def _substep(d: mjx.Data, _: Any) -> tuple[mjx.Data, None]:
            return mjx.step(self._mjx_model, d), None

        data, _ = jax.lax.scan(_substep, data, None, length=self._substeps)

        # Resample velocity command every 250 policy steps (5.0 s).
        resample = (step_idx % 250) == 0
        cmd = jp.where(resample, _sample_command(rng_cmd), state.info["cmd"])

        obs, proj_g = self._compute_obs(data, cmd, raw_action, rng_obs)

        # Body-frame base linear/angular velocity for reward terms.
        base_rot = data.xmat[self.idx_map.base_body_id].reshape(3, 3)
        local_linvel = base_rot.T @ data.qvel[:3]
        local_angvel = base_rot.T @ data.cvel[self.idx_map.base_body_id, :3]

        lin_err_sq = jp.sum(jp.square(local_linvel[:2] - cmd[:2]))
        yaw_err_sq = jp.square(local_angvel[2] - cmd[2])
        tracking_lin = jp.exp(-lin_err_sq / 0.25)
        tracking_yaw = jp.exp(-yaw_err_sq / 0.25)

        orientation_pen = jp.sum(jp.square(proj_g[:2]))
        z_vel_pen = jp.square(local_linvel[2])
        angvel_xy_pen = jp.sum(jp.square(local_angvel[:2]))
        torque_sq = jp.sum(jp.square(data.actuator_force[self._actuator_ids]))
        action_rate = jp.sum(jp.square(raw_action - state.info["last_action"]))
        pose_pen = jp.sum(jp.square(data.qpos[self._qpos_adrs] - self._default_q))

        tilt = jp.arccos(jp.clip(-proj_g[2], -1.0, 1.0))
        fallen = (tilt > MAX_TILT_RAD) | (data.qpos[2] < 0.14)
        done = jp.where(fallen | (step_idx >= self.episode_length), 1.0, 0.0)

        reward = (
            1.5 * tracking_lin
            + 0.75 * tracking_yaw
            - 2.0 * orientation_pen
            - 1.0 * z_vel_pen
            - 0.05 * angvel_xy_pen
            - 1e-4 * torque_sq
            - 0.02 * action_rate
            - 0.05 * pose_pen
            - 5.0 * fallen.astype(jp.float32)
        ) * self.spec.policy_dt

        info = {
            "rng": rng,
            "cmd": cmd,
            "last_action": raw_action,
            "prev_action": raw_action,
            "step": step_idx,
        }
        metrics = {
            "tracking_lin": tracking_lin,
            "tracking_yaw": tracking_yaw,
            "lin_vel_err": jp.sqrt(lin_err_sq),
            "yaw_vel_err": jp.sqrt(yaw_err_sq),
            "torque_sq": torque_sq,
            "base_height": data.qpos[2],
        }
        return State(data, obs, reward, done, metrics, info)


def make_domain_randomization_fn(
    sys: mjx.Model,
    idx_map: MjxIndexMap,
    spec: TrainingSpec,
) -> Callable[[mjx.Model, jax.Array], tuple[mjx.Model, mjx.Model]]:
    """Return a Brax-compatible ``randomization_fn`` randomizing floor+feet friction, mass & PD."""
    friction_geom_ids = jp.array([idx_map.floor_geom_id, *idx_map.foot_geom_ids], dtype=jp.int32)
    act_ids = jp.array(idx_map.actuator_ids, dtype=jp.int32)

    def rand_env(rng: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        r_fric, r_mass, r_kp, r_kd = jax.random.split(rng, 4)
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
        geom_friction = sys.geom_friction.at[friction_geom_ids, 0].set(mu)
        new_base_mass = jp.maximum(2.0, sys.body_mass[idx_map.base_body_id] + mass_delta)
        body_mass = sys.body_mass.at[idx_map.base_body_id].set(new_base_mass)

        gainprm = sys.actuator_gainprm.at[act_ids, 0].multiply(kp_scale)
        biasprm = sys.actuator_biasprm.at[act_ids, 1].multiply(kp_scale)
        biasprm = biasprm.at[act_ids, 2].multiply(kd_scale)
        return geom_friction, body_mass, gainprm, biasprm, mu

    def randomization_fn(
        model: mjx.Model,
        rng: jax.Array,
    ) -> tuple[mjx.Model, mjx.Model]:
        geom_friction, body_mass, gainprm, biasprm, _ = jax.vmap(rand_env)(rng)
        in_axes = jax.tree_util.tree_map(lambda _: None, model)
        in_axes = in_axes.tree_replace(
            {
                "geom_friction": 0,
                "body_mass": 0,
                "actuator_gainprm": 0,
                "actuator_biasprm": 0,
            }
        )
        rand_model = model.tree_replace(
            {
                "geom_friction": geom_friction,
                "body_mass": body_mass,
                "actuator_gainprm": gainprm,
                "actuator_biasprm": biasprm,
            }
        )
        return rand_model, in_axes

    return randomization_fn


def train_go2_ppo(
    spec: TrainingSpec | None = None,
    *,
    num_timesteps: int = 30_000_000,
    num_envs: int = 2048,
    seed: int = 0,
    progress_fn: Callable[[int, dict[str, Any]], None] | None = None,
) -> tuple[Callable[..., Any], Any, dict[str, Any], Go2LocomotionEnv]:
    """Train Go2 locomotion PPO in MJX using exact ``TrainingSpec`` architecture."""
    cfg = spec if spec is not None else TrainingSpec()
    env = Go2LocomotionEnv(cfg)
    network_factory = functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=cfg.hidden_dims,
        value_hidden_layer_sizes=(256, 256),
        activation=linen.tanh,
    )
    randomization_fn = (
        make_domain_randomization_fn(env.sys, env.idx_map, cfg)
        if cfg.enable_domain_randomization
        else None
    )

    make_inference_fn, params, metrics = ppo_train.train(
        environment=env,
        num_timesteps=num_timesteps,
        num_evals=10,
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
        num_envs=num_envs,
        batch_size=256,
        seed=seed,
        network_factory=network_factory,
        randomization_fn=randomization_fn,
        progress_fn=progress_fn,
    )
    return make_inference_fn, params, metrics, env

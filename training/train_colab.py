"""Headless Colab CLI training entrypoint for Unitree Go2 MuJoCo MJX PPO.

Run via ``google-colab-cli``:
    colab exec --session go2-train --timeout 0 \\
        --env GO2_DR=1 --env GO2_TIMESTEPS=30000000 --env GO2_NUM_ENVS=2048 \\
        --file training/train_colab.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import jax
import numpy as np


def main() -> None:
    repo_dir = Path(os.environ.get("GO2_REPO_DIR", "/content/robot-dog"))
    for p in (repo_dir / "src", repo_dir):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    from robot_dog.policy import OnnxPolicy
    from robot_dog.training_export import (
        export_brax_ppo_to_onnx,
        extract_brax_ppo_weights,
        save_mlp_checkpoint_npz,
    )
    from robot_dog.training_spec import TrainingSpec
    from training.go2_mjx_env import train_go2_ppo
    from training.go2_recovery_env import train_go2_recovery_ppo

    profile = os.environ.get("GO2_PROFILE", "trot").strip().lower()
    enable_dr = os.environ.get("GO2_DR", "1").strip() not in ("0", "false", "False", "no")
    default_steps = "20000000" if profile == "recover" else "32000000"
    num_timesteps = int(os.environ.get("GO2_TIMESTEPS", default_steps))
    num_envs = int(os.environ.get("GO2_NUM_ENVS", "4096"))
    seed = int(os.environ.get("GO2_SEED", "0"))
    if profile == "trot":
        spec = TrainingSpec.trotting(enable_domain_randomization=enable_dr)
        tag = "trot" if enable_dr else "trot_nodr"
        train_fn = train_go2_ppo
    elif profile == "recover":
        spec = TrainingSpec.recovery(enable_domain_randomization=enable_dr)
        tag = "recover" if enable_dr else "recover_nodr"
        train_fn = train_go2_recovery_ppo
    elif profile == "v1":
        spec = TrainingSpec(enable_domain_randomization=enable_dr)
        tag = "dr" if enable_dr else "baseline"
        train_fn = train_go2_ppo
    else:
        raise ValueError(
            f"Unsupported GO2_PROFILE={profile!r} (expected 'trot', 'recover', or 'v1')"
        )

    devices = jax.devices()
    print(f"JAX devices: {devices}", flush=True)
    if not any(d.platform == "gpu" for d in devices):
        print("WARNING: No GPU device detected; training on CPU will be slow!", flush=True)

    print(
        f"Starting Go2 MJX PPO run | profile={profile} | tag={tag} | "
        f"obs_dim={spec.obs_dim} (H={spec.obs_history_len}) | "
        f"steps={num_timesteps:,} | envs={num_envs} | seed={seed} | dr={enable_dr}",
        flush=True,
    )

    t0 = time.monotonic()

    def progress_fn(num_steps: int, metrics: dict) -> None:
        elapsed = time.monotonic() - t0
        reward = float(metrics.get("eval/episode_reward", 0.0))
        if profile == "recover":
            ep_len = max(1.0, float(metrics.get("eval/avg_episode_length", 1.0)))
            upright = float(metrics.get("eval/episode_upright", 0.0)) / ep_len
            height = float(metrics.get("eval/episode_base_height", 0.0)) / ep_len
            recov = float(metrics.get("eval/episode_is_recovered", 0.0)) / ep_len
            print(
                f"[{elapsed:6.1f}s] steps={num_steps:>10,} | "
                f"reward={reward:8.2f} | upright={upright:+.3f} | "
                f"h={height:.3f}m | recov={recov * 100:.1f}%",
                flush=True,
            )
        else:
            lin_err = float(metrics.get("eval/episode_lin_vel_err", 0.0))
            fwd_vel = float(metrics.get("eval/episode_forward_vel", 0.0))
            print(
                f"[{elapsed:6.1f}s] steps={num_steps:>10,} | "
                f"reward={reward:8.2f} | lin_vel_err={lin_err:.3f} m/s | "
                f"fwd_vel={fwd_vel:.3f} m/s",
                flush=True,
            )

    out_dir = repo_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    def policy_params_fn(current_step: int, _make_policy: object, ckpt_params: tuple) -> None:
        if current_step <= 0:
            return
        try:
            norm_s, pol_p = ckpt_params[0], ckpt_params[1]
            ckpt_onnx = out_dir / f"go2_policy_{tag}_latest.onnx"
            ckpt_npz = out_dir / f"go2_policy_{tag}_latest.npz"
            export_brax_ppo_to_onnx(
                ckpt_onnx,
                norm_s,
                pol_p,
                spec=spec,
                extra_metadata={
                    "seed": str(seed),
                    "timesteps": str(int(current_step)),
                    "checkpoint": "latest",
                },
            )
            c_mean, c_std, c_layers = extract_brax_ppo_weights(
                norm_s, pol_p, obs_dim=spec.obs_dim
            )
            save_mlp_checkpoint_npz(ckpt_npz, c_mean, c_std, c_layers, spec=spec)
            print(f"[ckpt] Saved latest checkpoint at {int(current_step):,} steps", flush=True)
        except Exception as exc:
            print(f"[ckpt] WARNING: failed to save checkpoint: {exc}", flush=True)

    make_inference_fn, params, final_metrics, _env = train_fn(
        spec,
        num_timesteps=num_timesteps,
        num_envs=num_envs,
        seed=seed,
        progress_fn=progress_fn,
        policy_params_fn=policy_params_fn,
    )
    wall_s = time.monotonic() - t0
    print(f"Training completed in {wall_s:.1f}s ({wall_s / 60.0:.2f} min)", flush=True)
    print(f"Final metrics: {final_metrics}", flush=True)

    normalizer_state, policy_params = params[0], params[1]

    onnx_path = export_brax_ppo_to_onnx(
        out_dir / f"go2_policy_{tag}.onnx",
        normalizer_state,
        policy_params,
        spec=spec,
        extra_metadata={
            "seed": str(seed),
            "timesteps": str(num_timesteps),
            "train_wall_s": f"{wall_s:.1f}",
        },
    )
    mean, std, layers = extract_brax_ppo_weights(
        normalizer_state, policy_params, obs_dim=spec.obs_dim
    )
    npz_path = save_mlp_checkpoint_npz(
        out_dir / f"go2_policy_{tag}.npz",
        mean,
        std,
        layers,
        spec=spec,
    )

    # Verify exact JAX-to-ONNX parity on 16 random observations.
    jax_policy = make_inference_fn(params, deterministic=True)
    onnx_policy = OnnxPolicy(onnx_path)
    rng = jax.random.PRNGKey(42)
    scale = spec.action_clip if spec.output_tanh else 1.0
    max_diff = 0.0
    for _ in range(16):
        rng, k1, k2 = jax.random.split(rng, 3)
        obs = jax.random.normal(k1, (spec.obs_dim,))
        jax_act = np.asarray(jax_policy(obs, k2)[0], dtype=np.float32) * scale
        onnx_act = onnx_policy.infer(np.asarray(obs, dtype=np.float32))
        max_diff = max(max_diff, float(np.max(np.abs(jax_act - onnx_act))))

    print(f"Saved ONNX: {onnx_path} ({onnx_path.stat().st_size} bytes)", flush=True)
    print(f"Saved NPZ : {npz_path} ({npz_path.stat().st_size} bytes)", flush=True)
    print(f"Max |JAX - ONNX| diff across 16 random obs: {max_diff:.6f}", flush=True)
    assert max_diff < 1e-4, f"Export parity mismatch: {max_diff}"
    print("COLAB_TRAIN_OK", flush=True)


if __name__ == "__main__":
    main()

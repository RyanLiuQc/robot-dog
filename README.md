# Unitree Go2 Rugged Locomotion & Multi-Rate SITL Stack

A blind quadruped locomotion system for the **Unitree Go2** combining cloud GPU reinforcement learning (**MuJoCo MJX / JAX** on Google Colab T4, exported to **ONNX**) with a **decoupled, multi-rate Software-in-the-Loop (SITL)** control stack running natively on macOS over **ZeroMQ**.

Designed to mirror real robotics software boundaries (like LCM/DDS on hardware quadrupeds) without ROS 2 VM overhead on Apple Silicon.

## System Architecture

```mermaid
flowchart LR
    subgraph Cloud["Offline Cloud Training (Colab T4)"]
        MJX["MuJoCo MJX + PPO (JAX) - parallel envs + domain rand"]
        ONNX["Exported Policy (policy.onnx)"]
        MJX -->|"export weights"| ONNX
    end

    subgraph Local["Local SITL Runtime (Native Python + ZeroMQ)"]
        Plant["Plant Process (MuJoCo 1000 Hz) - physics, viewer, terrain/ice, noise, torque limits"]
        Ctrl["Onboard Controller - state estimator (500 Hz), ONNX policy (50 Hz), watchdog"]
        Ops["Operator & Telemetry (20 Hz) - steering, shove/ice triggers, metrics"]

        Plant -->|"SensorState (500 Hz, tcp:5555)"| Ctrl
        Ctrl -->|"MotorCommand (500 Hz, tcp:5556)"| Plant
        Ops -->|"VelocityCommand (20 Hz, tcp:5557)"| Ctrl
        Ops -->|"DisturbanceCommand (tcp:5559)"| Plant
        Plant -.->|"TelemetryFrame (20 Hz, tcp:5558)"| Ops
    end

    ONNX -->|"load file"| Ctrl
```

## Key Engineering Design

- **Strict Proprioceptive Boundary:** `SensorState` carries only IMU orientation/gyro/accel and joint encoder positions/velocities. Ground-truth world pose, linear velocity, ground friction, and disturbance events never cross into the Controller process, and `robot_dog.config` / `robot_dog.protocol` / `robot_dog.estimator` / `robot_dog.policy` / `robot_dog.controller` / `robot_dog.operator` have zero `mujoco` imports.
- **Separated Operator Channels:** Steering commands (`VelocityCommand`, `Ops -> Ctrl`) and simulator disturbances (`DisturbanceCommand`, `Ops -> Plant`) run on distinct ZeroMQ endpoints.
- **Multi-Rate Timing & Safety:** Physics steps at **1000 Hz** (`SIM_DT = 0.001`), sensor/actuator PD exchange runs at **500 Hz** (`CONTROL_DT = 0.002`), policy inference runs at **50 Hz** (`POLICY_DT = 0.02`), and operator/telemetry runs at **20 Hz** (`OPERATOR_DT = 0.05`). A **50 ms** watchdog puts motors limp if the Controller stalls or dies, e-stop latches until explicitly cleared, and tilt recovery uses hysteresis.
- **Hardware-Faithful Model Contract:** Validates the official MuJoCo Menagerie Unitree Go2 model (`assets/unitree_go2/`) at load time against exact joint/actuator ordering, `imu` site presence, unit gear ratios, `home` pose, and peak torque limits (`23.7 Nm` abduction/thigh, `45.43 Nm` calf).
- **Lightweight ONNX Runtime:** Local execution uses single-threaded CPU `onnxruntime` and NumPy with zero dependency on JAX or Colab.
- **Strict Wire Validation:** All ZeroMQ messages are versioned, single-frame (`CONFLATE=1`-safe where appropriate) JSON envelopes that reject unknown/extra/duplicate keys, non-finite floats, `NaN`/`Infinity` constants, float `schema_version`, unnormalized quaternions, negative PD gains, and huge-integer overflows.

## Quickstart

Requires Python `>=3.10` and [`uv`](https://docs.astral.sh/uv/) (or standard `pip`).

```bash
python3 -m venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

Run tests and linting:

```bash
.venv/bin/pytest -v
.venv/bin/ruff check src tests scripts training
```

## Live 3D Demo (3-Process SITL on macOS)

Uses `models/go2_policy_dr.onnx` automatically if present (or falls back to a generated standing ONNX policy).

```bash
# Terminal 1: Launch Plant (3D viewer) + Onboard Controller processes
.venv/bin/mjpython scripts/run_sitl.py

# Terminal 2: Launch interactive keyboard Operator Console (20 Hz HUD)
.venv/bin/python -m robot_dog.operator
```

Operator hotkeys: `w/s` forward/back, `a/d` strafe, `q/e` yaw, `x`/`0` stop, `p` lateral shove, `i` toggle ice (`μ=0.16`), `space`/`!` latched e-stop.

Or run the self-contained scripted showcase (stand → forward → shove → ice → shove → stop):

```bash
.venv/bin/mjpython scripts/run_sitl.py --scripted --terrain rough
```

## Cloud GPU Training (Colab T4 + MJX)

Train with `google-colab-cli` (see `training/train_colab.py`) or open `training/train_go2_mjx.ipynb` in Google Colab with a **T4 GPU** runtime:

```bash
uv tool install google-colab-cli
colab new --session go2-train --gpu T4
colab exec --session go2-train --timeout 0 --env GO2_DR=1 --env GO2_TIMESTEPS=10000000 --env GO2_NUM_ENVS=2048 --file training/train_colab.py
colab download --session go2-train /content/robot-dog/models/go2_policy_dr.onnx models/go2_policy_dr.onnx
colab stop --session go2-train
```

## Reproducible Benchmarks

```bash
.venv/bin/python scripts/bench_plant.py
.venv/bin/python scripts/bench_sitl.py
.venv/bin/python scripts/bench_robustness.py --policy models/go2_policy_dr.onnx --seeds 5
```

### Real-Time SITL Systems Metrics (MacBook Air M2, 8 GB)

| Metric | Measured Result |
| :--- | :--- |
| Plant 500 Hz compute (1000 Hz physics) | mean `0.472 ms` / P95 `0.715 ms` / P99 `0.937 ms` (`0.17%` missed > `2 ms`) |
| Controller 500/50 Hz compute | mean `0.212 ms` / P99 `0.471 ms` (`0 / 0` dropped packets) |
| ONNX `45→128→128→12` CPU inference (SITL / eval) | mean `0.049 ms` / P99 `0.253 ms` (`0.013 ms` / `0.046 ms` in headless loop) |
| Watchdog fail-safe cutoff (controller killed) | `51.86 ms` (`0` spurious active trips / `1` crash trip) |
| Sensor sample → sub cross-process ZMQ (`delay_steps=0`) | P50 `0.255 ms` / P95 `0.450 ms` |

### Robustness Suite (`go2_policy_dr.onnx`, 10M steps DR on Colab T4, 5 seeds)

*Note: this 10M-step DR checkpoint is a balancing/disturbance-hardened policy (survives down to `μ = 0.10` ice and `80 N` planar shoves; CoT is reported as `n/a (static)` when mean speed `< 0.05 m/s`). Compare any future baseline or trotting checkpoint with `--compare PATH`.*

| Policy | Scenario | Survival | vx RMSE | vy RMSE | yaw RMSE | Height | Sat % | CoT |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| go2_policy_dr | flat_nominal | 100% | 0.482 m/s | 0.024 m/s | 0.026 rad/s | 0.235 m | 0.0% | n/a (static) |
| go2_policy_dr | push_recovery (`80 N`) | 100% | 0.285 m/s | 0.037 m/s | 0.029 rad/s | 0.237 m | 0.0% | n/a (static) |
| go2_policy_dr | ice_slip (`μ=0.20`, `40 N`) | 100% | 0.282 m/s | 0.028 m/s | 0.014 rad/s | 0.239 m | 0.0% | n/a (static) |
| go2_policy_dr | rough_terrain | 100% | 0.285 m/s | 0.025 m/s | 0.025 rad/s | 0.238 m | 0.0% | n/a (static) |

Minimum slippery friction survived in ladder sweep: **`μ = 0.10`** (`kp=35.0, kd=0.5`, `Max |JAX - ONNX| = 0.000001`).

## Roadmap

- [x] **M1:** Repository scaffold, Unitree Go2 Menagerie assets, shared config, and typed ZeroMQ contracts (`Plant` <-> `Controller` <-> `Operator`).
- [x] **M2:** MuJoCo Plant Server (1000 Hz physics, 500 Hz noisy/delayed sensors, torque clamping, watchdog limp-mode, terrain/ice & shove triggers, 3D viewer).
- [x] **M3:** Onboard Controller Process (500 Hz proprioceptive state estimator, 50 Hz ONNX policy runner, safety watchdog & e-stop latching).
- [x] **M4:** Google Colab T4 MuJoCo MJX (JAX) PPO training env, CLI & notebook with domain randomization and verified ONNX export.
- [x] **M5:** Operator Console (20 Hz steering, live shove/ice triggers, telemetry HUD & CSV logger), unified 3-process launcher, and reproducible robustness benchmark suite.

## Attribution

Unitree Go2 URDF/MJCF model and meshes under `assets/unitree_go2/` are sourced from [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) (see `assets/unitree_go2/LICENSE`).

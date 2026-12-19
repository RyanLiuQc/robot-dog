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

- **Strict Proprioceptive Boundary:** `SensorState` carries only IMU orientation/gyro/accel and joint encoder positions/velocities. Ground-truth world pose, linear velocity, ground friction, and disturbance events never cross into the Controller process, and `robot_dog.config` / `robot_dog.protocol` have zero `mujoco` imports.
- **Separated Operator Channels:** Steering commands (`VelocityCommand`, `Ops -> Ctrl`) and simulator disturbances (`DisturbanceCommand`, `Ops -> Plant`) run on distinct ZeroMQ endpoints.
- **Multi-Rate Timing & Safety:** Physics steps at **1000 Hz** (`SIM_DT = 0.001`), sensor/actuator PD exchange runs at **500 Hz** (`CONTROL_DT = 0.002`), policy inference runs at **50 Hz** (`POLICY_DT = 0.02`), and operator/telemetry runs at **20 Hz** (`OPERATOR_DT = 0.05`). A **50 ms** watchdog puts motors limp if the Controller stalls or dies.
- **Hardware-Faithful Model Contract:** Validates the official MuJoCo Menagerie Unitree Go2 model (`assets/unitree_go2/`) at load time against exact joint/actuator ordering, `imu` site presence, unit gear ratios, `home` pose, and peak torque limits (`23.7 Nm` abduction/thigh, `45.43 Nm` calf).
- **Lightweight ONNX Runtime:** Local execution uses CPU `onnxruntime` and NumPy with zero dependency on JAX or Colab.
- **Strict Wire Validation:** All ZeroMQ messages are versioned, single-frame (`CONFLATE=1`-safe) JSON envelopes that reject unknown/extra/duplicate keys, non-finite floats, `NaN`/`Infinity` constants, float `schema_version`, unnormalized quaternions, negative PD gains, and huge-integer overflows.

## Quickstart

Requires Python `>=3.10` and [`uv`](https://docs.astral.sh/uv/) (or standard `pip`).

```bash
python3 -m venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

Run tests and linting:

```bash
.venv/bin/pytest -v
.venv/bin/ruff check src tests
```

## Roadmap

- [x] **M1:** Repository scaffold, Unitree Go2 Menagerie assets, shared config, and typed ZeroMQ contracts (`Plant` <-> `Controller` <-> `Operator`).
- [ ] **M2:** MuJoCo Plant Server (1000 Hz physics, 500 Hz noisy/delayed sensors, torque clamping, watchdog limp-mode, terrain/ice & shove triggers, 3D viewer).
- [ ] **M3:** Onboard Controller Process (500 Hz proprioceptive state estimator, 50 Hz ONNX policy runner, safety watchdog).
- [ ] **M4:** Google Colab T4 MuJoCo MJX (JAX) PPO training notebook with domain randomization and ONNX export.
- [ ] **M5:** Operator Console (20 Hz steering, live shove/ice triggers, telemetry plots), unified launcher, and reproducible benchmark suite.

## Benchmarks

*Populated after M2–M5 benchmark scripts are implemented and executed.*

| Category | Metric | Target / Baseline | Result |
| :--- | :--- | :--- | :--- |
| Real-Time SITL | 500 Hz ZeroMQ loop P99 RTT & missed-tick rate | TBD (M2–M3) | Pending |
| Real-Time SITL | Watchdog fail-safe cutoff time | `<= 50 ms` | Pending |
| Inference | 50 Hz ONNX CPU inference latency | TBD (M3) | Pending |
| Locomotion | Velocity tracking RMSE (`vx`, `vy`, `yaw_rate`) | TBD (M4–M5) | Pending |
| Robustness | Push-recovery survival rate (N seeds, lateral impulse) | DR vs. no-DR ablation | Pending |
| Robustness | Minimum slippery friction `mu` survived | TBD (M4–M5) | Pending |
| Actuator Realism | Torque saturation rate (`23.7 / 45.43 Nm`) & Cost of Transport | TBD (M4–M5) | Pending |

## Attribution

Unitree Go2 URDF/MJCF model and meshes under `assets/unitree_go2/` are sourced from [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) (see `assets/unitree_go2/LICENSE`).

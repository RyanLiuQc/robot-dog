# Unitree Go2 Rugged Locomotion & Multi-Rate SITL Stack

A blind quadruped locomotion system for the **Unitree Go2** combining cloud GPU reinforcement learning (**MuJoCo MJX / JAX** on Google Colab T4, exported to **ONNX**) with a **decoupled, multi-rate Software-in-the-Loop (SITL)** control stack running natively on macOS over **ZeroMQ**.

Designed to mirror real robotics software boundaries (like LCM/DDS on hardware quadrupeds) without ROS 2 VM overhead on Apple Silicon.

## System Architecture

```mermaid
flowchart LR
    subgraph Cloud["Offline Cloud Training (Colab T4)"]
        MJX["MuJoCo MJX + Brax PPO (JAX)"]
        Trot["trot.onnx (H=5)"]
        Recov["recover.onnx (H=5)"]
        MJX -->|"export weights"| Trot
        MJX -->|"export weights"| Recov
    end

    subgraph Local["Local SITL Runtime (Native Python + ZeroMQ)"]
        Plant["Plant Process (MuJoCo 1000 Hz) - physics, viewer, terrain/obstacles/ice, IMU, 2D LiDAR"]
        Ctrl["Onboard Controller (zero mujoco) - 500 Hz estimator, 50 Hz Skill FSM, ONNX policies"]
        Nav["Autonomous Navigator (zero mujoco) - 15 Hz occupancy grid, A* + DWA"]
        Ops["Operator Console (zero mujoco) - 20 Hz steering override, shove/ice/e-stop"]
        Rec["Flight Recorder (async) - .jsonl.gz bags, deterministic replay, HTML/SVG scorecard"]

        Plant -->|"SensorState (500 Hz, :5555)"| Ctrl
        Ctrl -->|"MotorCommand (500 Hz, :5556)"| Plant
        Plant -->|"PerceptionFrame (15 Hz, :5560)"| Nav
        Nav -->|"VelocityCommand (:5561)"| Ctrl
        Ops -->|"VelocityCommand override (:5557)"| Ctrl
        Ops -->|"DisturbanceCommand (:5559)"| Plant
        Plant -.->|"TelemetryFrame (20 Hz, :5558)"| Ops
        Plant -.->|"all ZMQ topics (passive)"| Rec
    end

    Trot -->|"load file"| Ctrl
    Recov -->|"load file"| Ctrl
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

Uses `models/go2_policy_trot.onnx` (plus `models/go2_policy_recover.onnx` when present for autonomous fall recovery) automatically. Falls back to `models/go2_policy_dr.onnx`, then a generated standing ONNX policy.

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

Or launch the **4-process autonomous LiDAR obstacle-avoidance demo** (`Plant` + `Controller` + `Navigator` over ZeroMQ):

```bash
.venv/bin/mjpython scripts/run_sitl.py --terrain obstacles --navigate --goal 5.0 0.0
```

Record a full mission flight bag and generate an offline deterministic replay + HTML/SVG scorecard:

```bash
.venv/bin/mjpython scripts/run_sitl.py --terrain obstacles --navigate --duration-s 10 --record bags/demo_mission.jsonl.gz
.venv/bin/python scripts/replay_scorecard.py --bag bags/demo_mission.jsonl.gz --html-out reports/demo_scorecard.html
```

## Cloud GPU Training (Colab T4 + MJX)

Train with `google-colab-cli` (see `training/train_colab.py`) or open `training/train_go2_mjx.ipynb` in Google Colab with a **T4 GPU** runtime:

```bash
uv tool install google-colab-cli
colab new --session go2-train --gpu T4
colab exec --session go2-train --timeout 0 --env GO2_PROFILE=trot --env GO2_DR=1 --env GO2_TIMESTEPS=32000000 --env GO2_NUM_ENVS=4096 --file training/train_colab.py
colab download --session go2-train /content/robot-dog/models/go2_policy_trot.onnx models/go2_policy_trot.onnx
colab stop --session go2-train
```

## Reproducible Benchmarks

```bash
.venv/bin/python scripts/bench_plant.py
.venv/bin/python scripts/bench_sitl.py
.venv/bin/python scripts/bench_robustness.py --policy models/go2_policy_trot.onnx --compare models/go2_policy_dr.onnx --seeds 5
```

### Real-Time SITL Systems Metrics (MacBook Air M2, 8 GB)

| Metric | Measured Result |
| :--- | :--- |
| Plant 500 Hz compute (1000 Hz physics) | mean `0.472 ms` / P95 `0.715 ms` / P99 `0.937 ms` (`0.17%` missed > `2 ms`) |
| Controller 500/50 Hz compute | mean `0.212 ms` / P99 `0.471 ms` (`0 / 0` dropped packets) |
| ONNX `45→128→128→12` CPU inference (SITL / eval) | mean `0.049 ms` / P99 `0.253 ms` (`0.013 ms` / `0.046 ms` in headless loop) |
| Watchdog fail-safe cutoff (controller killed) | `51.86 ms` (`0` spurious active trips / `1` crash trip) |
| Sensor sample → sub cross-process ZMQ (`delay_steps=0`) | P50 `0.255 ms` / P95 `0.450 ms` |

### Robustness A/B Suite (`go2_policy_trot` V2 vs `go2_policy_dr` V1, 5 seeds)

V2 (`go2_policy_trot.onnx`) uses a **5-frame proprioceptive history stack** (`obs_dim=225`, `256→128` Tanh MLP) trained for `33.4M` steps on Colab T4 (`53.4 min`, `Max |JAX - ONNX| = 0.000002`, `iterations=2`). Compared to the V1 standing/balancing baseline (`go2_policy_dr.onnx`), V2 slashes `flat_nominal` `vx RMSE` by **72.6%** (`0.482 → 0.132 m/s`) with finite Cost of Transport across every scenario.

| Policy | Scenario | Survival | vx RMSE | vy RMSE | yaw RMSE | Height | Sat % | CoT |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **go2_policy_trot (V2)** | flat_nominal | 100% | **0.132 m/s** | 0.042 m/s | 0.070 rad/s | 0.253 m | 0.0% | 1.68 |
| **go2_policy_trot (V2)** | push_recovery (`80 N`) | 100% | **0.153 m/s** | 0.057 m/s | 0.063 rad/s | 0.246 m | 0.0% | 1.39 |
| **go2_policy_trot (V2)** | ice_slip (`μ=0.20`, `40 N`) | 100% | **0.084 m/s** | 0.040 m/s | 0.053 rad/s | 0.246 m | 0.0% | 1.17 |
| **go2_policy_trot (V2)** | rough_terrain | 100% | **0.157 m/s** | 0.036 m/s | 0.059 rad/s | 0.247 m | 0.0% | 1.58 |
| go2_policy_dr (V1) | flat_nominal | 100% | 0.482 m/s | 0.024 m/s | 0.026 rad/s | 0.235 m | 0.0% | n/a (static) |
| go2_policy_dr (V1) | push_recovery (`80 N`) | 100% | 0.285 m/s | 0.037 m/s | 0.029 rad/s | 0.237 m | 0.0% | n/a (static) |
| go2_policy_dr (V1) | ice_slip (`μ=0.20`, `40 N`) | 100% | 0.282 m/s | 0.028 m/s | 0.014 rad/s | 0.239 m | 0.0% | n/a (static) |
| go2_policy_dr (V1) | rough_terrain | 100% | 0.285 m/s | 0.025 m/s | 0.025 rad/s | 0.238 m | 0.0% | n/a (static) |

Minimum slippery friction survived in ladder sweep: **`μ = 0.10`** for both policies (`kp=35.0, kd=0.5`, V2 ONNX mean/P99 `0.018 / 0.064 ms`, V1 ONNX mean/P99 `0.010 / 0.044 ms`).

### Fall-Recovery & Skill Supervisor Benchmark (`SkillSupervisor` + `go2_policy_recover.onnx`, 5 seeds)

Dedicated 5-frame recovery policy (`RECOVERY_ACTION_SCALE=0.85`, `kp=45.0, kd=1.0`, `25.6M` steps DR on Colab T4, `39.2 min`, `Max |JAX - ONNX| = 0.000001`) handed off via a `200 ms` linear target/gain blender inside `OnboardController`. Run with `.venv/bin/python scripts/bench_recovery.py --seeds 5`.

| Scenario | Recovery % | Mean Time-to-Feet | Handoff Torque Jump | Sat % | Final Height |
| :--- | :---: | :---: | :---: | :---: | :---: |
| side_fall (`±95°`) | **100%** | **1.06 s** | 6.03 Nm | 0.2% | 0.254 m |
| side_fall_ice (`±95°`, `μ=0.35`) | **100%** | **0.87 s** | 6.31 Nm | 0.2% | 0.254 m |
| upside_down (`±175°`) | 0% | n/a | 9.09 Nm | 0.0% | 0.078 m |

*Note: full supine (`±175°`) self-righting remains a future training curriculum target; side-falls on both dry ground and slippery ice recover reliably and blend smoothly back into trotting.*

### Autonomous LiDAR Navigation Benchmark (4-Process `A*` + `DWA` + Go2 Policies, 5 seeds)

Evaluates closed-loop simulated 2D LiDAR (`72` rays, `15 Hz`, static world geoms only) → log-odds occupancy grid → `A*` + vectorized `DWA` driving the real `go2_policy_trot.onnx` + `go2_policy_recover.onnx` stack across procedural obstacle courses (`scene_obstacles.xml`). Run with `.venv/bin/python scripts/bench_navigation.py --seeds 5`.

| Metric | Result |
| :--- | :---: |
| Goal Completion (`5` seeds) | **100%** |
| Zero-Collision Rate | **100%** |
| Survival Rate | **100%** |
| Mean Time-to-Goal | **9.00 s** |
| Path Efficiency (`straight / actual`) | **0.95** |
| Planner Latency (P50 / P99) | **2.07 / 7.45 ms** |

### Flight Recorder, Deterministic Replay & Scorecard (5-Process SITL)

Passively records all 7 ZeroMQ topics on a dedicated async gzip writer thread (zero blocking I/O on the 500 Hz loop), replays `OnboardController` and `AutonomousNavigator` offline without `mujoco` or wall-clock timing, and emits a zero-dependency HTML/SVG mission scorecard (`reports/demo_scorecard.html`).

| Metric | Measured Result (`10 s` autonomous obstacle run) |
| :--- | :---: |
| Frames recorded (`.jsonl.gz`) | **`10,404`** (`2.2 MB`, **`0` dropped**) |
| Plant loop jitter with recorder active | mean `0.525 ms` / P99 `1.118 ms` (`0.06%` missed, `0` wd trips) |
| Offline Controller replay determinism | **PASS (`0.000000 rad` max diff)** |
| Offline Navigator replay determinism | **PASS (`0.000000 m/s` max diff)** |

## Roadmap

- [x] **M1:** Repository scaffold, Unitree Go2 Menagerie assets, shared config, and typed ZeroMQ contracts (`Plant` <-> `Controller` <-> `Operator`).
- [x] **M2:** MuJoCo Plant Server (1000 Hz physics, 500 Hz noisy/delayed sensors, torque clamping, watchdog limp-mode, terrain/ice & shove triggers, 3D viewer).
- [x] **M3:** Onboard Controller Process (500 Hz proprioceptive state estimator, 50 Hz ONNX policy runner, safety watchdog & e-stop latching).
- [x] **M4:** Google Colab T4 MuJoCo MJX (JAX) PPO training env, CLI & notebook with domain randomization and verified ONNX export.
- [x] **M5:** Operator Console (20 Hz steering, live shove/ice triggers, telemetry HUD & CSV logger), unified 3-process launcher, and reproducible robustness benchmark suite.
- [x] **M6:** Agile history-conditioned trotting policy (5-frame obs history, Colab T4 MJX reward overhaul, `go2_policy_trot.onnx` verified at `0.132 m/s` flat `vx RMSE`, 100% survival, `Max |JAX - ONNX| = 0.000002`).
- [x] **M7:** Hierarchical Skill Supervisor FSM (`IDLE ↔ TROT ↔ RECOVER ↔ ESTOP`) + dedicated Colab T4 fall-recovery (`get-up`) ONNX policy (`100%` side-fall recovery in `0.87–1.06 s`, smooth `200 ms` handoff).
- [x] **M8:** Autonomous `Navigator` 4th ZMQ process (simulated 2D LiDAR + noisy pose, local occupancy grid, `A*` + `DWA` obstacle avoidance; `100%` goal completion & `100%` zero-collision across 5 seeds).
- [x] **M9:** Zero-drop ZMQ Flight Recorder (`.jsonl.gz` bags), deterministic offline replay harness (`0.000000` diff), and self-contained HTML/SVG mission scorecard generator.

## Attribution

Unitree Go2 URDF/MJCF model and meshes under `assets/unitree_go2/` are sourced from [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) (see `assets/unitree_go2/LICENSE`).

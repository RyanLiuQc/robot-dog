"""Shared robot constants, control rates, paths, and ZeroMQ endpoint configuration.

IMPORTANT: This module MUST NOT import ``mujoco`` so the onboard controller
process stays strictly decoupled from the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Repository paths
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
ASSETS_DIR: Path = REPO_ROOT / "assets"
GO2_DIR: Path = ASSETS_DIR / "unitree_go2"
GO2_MODEL_XML: Path = GO2_DIR / "go2.xml"
GO2_SCENE_XML: Path = GO2_DIR / "scene.xml"
GO2_ROUGH_SCENE_XML: Path = GO2_DIR / "scene_rough.xml"
GO2_OBSTACLES_SCENE_XML: Path = GO2_DIR / "scene_obstacles.xml"
GO2_MJX_SCENE_XML: Path = GO2_DIR / "scene_mjx.xml"
MODELS_DIR: Path = REPO_ROOT / "models"

# Control & simulation rates (matching blueprint.md)
SIM_DT: float = 0.001  # 1000 Hz MuJoCo physics step
CONTROL_DT: float = 0.002  # 500 Hz sensor / PD actuator tick
POLICY_DT: float = 0.02  # 50 Hz RL policy inference tick
OPERATOR_DT: float = 0.05  # 20 Hz operator command / telemetry tick

PHYSICS_SUBSTEPS: int = 2  # SIM_DT * 2 == CONTROL_DT
POLICY_DECIMATION: int = 10  # CONTROL_DT * 10 == POLICY_DT
WATCHDOG_TIMEOUT_S: float = 0.05  # Plant goes limp if controller stalls > 50 ms

NUM_JOINTS: int = 12

# Exact ordering from assets/unitree_go2/go2.xml
JOINT_NAMES: tuple[str, ...] = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
)

ACTUATOR_NAMES: tuple[str, ...] = (
    "FL_hip",
    "FL_thigh",
    "FL_calf",
    "FR_hip",
    "FR_thigh",
    "FR_calf",
    "RL_hip",
    "RL_thigh",
    "RL_calf",
    "RR_hip",
    "RR_thigh",
    "RR_calf",
)

# Foot collision geom names in assets/unitree_go2/go2.xml (priority=1 over floor).
FOOT_GEOM_NAMES: tuple[str, ...] = ("FL", "FR", "RL", "RR")

# Matching <key name="home"> in assets/unitree_go2/go2.xml
DEFAULT_JOINT_ANGLES: tuple[float, ...] = (
    0.0,
    0.9,
    -1.8,
    0.0,
    0.9,
    -1.8,
    0.0,
    0.9,
    -1.8,
    0.0,
    0.9,
    -1.8,
)

# Peak motor torque limits (Nm) from <motor ctrlrange="..."> in assets/unitree_go2/go2.xml
TORQUE_LIMITS: tuple[float, ...] = (
    23.7,
    23.7,
    45.43,
    23.7,
    23.7,
    45.43,
    23.7,
    23.7,
    45.43,
    23.7,
    23.7,
    45.43,
)

DEFAULT_KP: float = 20.0
DEFAULT_KD: float = 0.5
ACTION_SCALE: float = 0.25

# RL observation/action contract and onboard controller safety defaults
OBS_DIM: int = 45  # 3 gyro + 3 proj_g + 3 cmd_vel + 12 q_rel + 12 dq + 12 last_action
MAX_OBS_HISTORY_LEN: int = 16
DEFAULT_TROT_HISTORY_LEN: int = 5
ACTION_DIM: int = NUM_JOINTS
ACTION_CLIP: float = 2.0  # ±2.0 * 0.25 = ±0.5 rad around DEFAULT_JOINT_ANGLES
# Fall-recovery ("get-up") skill contract and hierarchical supervisor timing
RECOVERY_ACTION_SCALE: float = 0.85  # ±1.7 rad around DEFAULT_JOINT_ANGLES for full roll-over ROM
RECOVERY_ACTION_CLIP: float = 2.0
RECOVERY_UPRIGHT_TILT_RAD: float = 0.40  # ~23 deg upright exit threshold
RECOVERY_MAX_GYRO_RAD_S: float = 1.5  # settled body angular velocity threshold
RECOVERY_HOLD_TICKS: int = 150  # 0.30 s continuous upright hold at 500 Hz
RECOVERY_MAX_DURATION_S: float = 6.0  # safety timeout into latched ESTOP
SKILL_HANDOFF_DURATION_S: float = 0.20  # 100 ticks at 500 Hz linear target/gain blend
MAX_TILT_RAD: float = 1.05  # ~60 deg fall/safety cutoff
OPERATOR_TIMEOUT_S: float = 0.5  # zero stale velocity commands after 500 ms

# Default localhost ZeroMQ TCP endpoints
DEFAULT_SENSOR_ADDR: str = "tcp://127.0.0.1:5555"
DEFAULT_MOTOR_ADDR: str = "tcp://127.0.0.1:5556"
DEFAULT_OPERATOR_ADDR: str = "tcp://127.0.0.1:5557"
DEFAULT_TELEMETRY_ADDR: str = "tcp://127.0.0.1:5558"
DEFAULT_DISTURBANCE_ADDR: str = "tcp://127.0.0.1:5559"
DEFAULT_PERCEPTION_ADDR: str = "tcp://127.0.0.1:5560"
DEFAULT_NAV_CMD_ADDR: str = "tcp://127.0.0.1:5561"

# 2D LiDAR perception rate and geometry (Plant -> Navigator)
PERCEPTION_DT: float = 1.0 / 15.0  # ~15 Hz
PERCEPTION_DECIMATION: int = 33  # 500 Hz / 33 ~= 15.15 Hz
LIDAR_NUM_RAYS: int = 72
LIDAR_MIN_RANGE_M: float = 0.15
LIDAR_MAX_RANGE_M: float = 8.0


@dataclass(frozen=True)
class ZmqEndpoints:
    """ZeroMQ endpoint bundle shared by Plant, Controller, Operator, and Navigator."""

    sensor_addr: str = DEFAULT_SENSOR_ADDR
    motor_addr: str = DEFAULT_MOTOR_ADDR
    operator_addr: str = DEFAULT_OPERATOR_ADDR
    telemetry_addr: str = DEFAULT_TELEMETRY_ADDR
    disturbance_addr: str = DEFAULT_DISTURBANCE_ADDR
    perception_addr: str = DEFAULT_PERCEPTION_ADDR
    nav_cmd_addr: str = DEFAULT_NAV_CMD_ADDR

    @classmethod
    def from_ports(
        cls,
        sensor_port: int,
        motor_port: int,
        operator_port: int,
        telemetry_port: int,
        disturbance_port: int,
        host: str = "127.0.0.1",
        *,
        perception_port: int | None = None,
        nav_cmd_port: int | None = None,
    ) -> ZmqEndpoints:
        """Build localhost endpoints from explicit ports (useful for isolated tests)."""
        p_port = (
            (0 if disturbance_port == 0 else disturbance_port + 1)
            if perception_port is None
            else perception_port
        )
        n_port = (
            (0 if disturbance_port == 0 else disturbance_port + 2)
            if nav_cmd_port is None
            else nav_cmd_port
        )
        return cls(
            sensor_addr=f"tcp://{host}:{sensor_port}",
            motor_addr=f"tcp://{host}:{motor_port}",
            operator_addr=f"tcp://{host}:{operator_port}",
            telemetry_addr=f"tcp://{host}:{telemetry_port}",
            disturbance_addr=f"tcp://{host}:{disturbance_port}",
            perception_addr=f"tcp://{host}:{p_port}",
            nav_cmd_addr=f"tcp://{host}:{n_port}",
        )

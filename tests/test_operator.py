"""Tests for OperatorConsole hotkeys, HUD, CSV logging, malformed telemetry, and isolation."""

from __future__ import annotations

import csv
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import zmq

from robot_dog.config import NUM_JOINTS, ZmqEndpoints
from robot_dog.operator import (
    ICE_FRICTION_SCALE,
    VX_MAX,
    VX_MIN,
    OperatorConfig,
    OperatorConsole,
    OperatorState,
    apply_key,
)
from robot_dog.protocol import DisturbanceCommand, TelemetryFrame, ZmqPublisher, ZmqSubscriber


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _ephemeral_endpoints() -> ZmqEndpoints:
    return ZmqEndpoints.from_ports(
        _free_port(), _free_port(), _free_port(), _free_port(), _free_port()
    )


def _sample_telem(
    *, active_friction: float = 0.8, watchdog_tripped: bool = False
) -> TelemetryFrame:
    return TelemetryFrame(
        seq=5,
        sim_time=1.25,
        wall_time=10.0,
        base_height=0.23,
        base_linvel=(0.35, -0.02, 0.01),
        cmd_vx=0.3,
        cmd_vy=0.0,
        cmd_yaw_rate=0.0,
        joint_torques=(10.0,) * NUM_JOINTS,
        watchdog_tripped=watchdog_tripped,
        active_friction=active_friction,
    )


def test_apply_key_steering_clamping_shove_ice_and_estop() -> None:
    st = OperatorState(shove_magnitude_n=80.0)
    for _ in range(20):
        st, shove, fric = apply_key(st, "w")
        assert shove is None and fric is None
    assert st.vx == pytest.approx(VX_MAX)

    for _ in range(20):
        st, _, _ = apply_key(st, "s")
    assert st.vx == pytest.approx(VX_MIN)

    st, _, _ = apply_key(st, "a")
    st, _, _ = apply_key(st, "q")
    assert st.vy > 0.0 and st.yaw_rate > 0.0

    # Stop key zeros velocities.
    st, _, _ = apply_key(st, "x")
    assert (st.vx, st.vy, st.yaw_rate) == (0.0, 0.0, 0.0)

    # Shove alternates direction.
    st, shove1, _ = apply_key(st, "p")
    assert shove1 == (0.0, 80.0, 0.0)
    st, shove2, _ = apply_key(st, "p")
    assert shove2 == (0.0, -80.0, 0.0)

    # Ice toggles between ICE_FRICTION_SCALE and 1.0.
    st, _, f1 = apply_key(st, "i")
    assert st.ice_enabled is True and f1 == pytest.approx(ICE_FRICTION_SCALE)
    st, _, f2 = apply_key(st, "i")
    assert st.ice_enabled is False and f2 == pytest.approx(1.0)

    # Space latches e-stop and zeros velocity; unrecognized key is a no-op.
    st, _, _ = apply_key(st, "w")
    st, _, _ = apply_key(st, " ")
    assert st.emergency_stop is True
    assert (st.vx, st.vy, st.yaw_rate) == (0.0, 0.0, 0.0)
    assert apply_key(st, "z") == (st, None, None)


def test_format_hud_states() -> None:
    ep = _ephemeral_endpoints()
    with OperatorConsole(OperatorConfig(endpoints=ep)) as ops:
        hud_wait = ops.format_hud(None)
        assert "waiting" in hud_wait
        assert "ARMED" in hud_wait

        ops.handle_key("i")
        ops.handle_key(" ")
        hud = ops.format_hud(_sample_telem(active_friction=0.16, watchdog_tripped=True))
        assert "LATCHED" in hud
        assert "ICE" in hud
        assert "TRIPPED" in hud
        assert "0.16" in hud


def test_csv_logging_and_malformed_telemetry_resilience(tmp_path: Path) -> None:
    ep = _ephemeral_endpoints()
    csv_path = tmp_path / "telemetry.csv"
    ctx = zmq.Context()
    raw_pub = ctx.socket(zmq.PUB)
    raw_pub.setsockopt(zmq.LINGER, 0)
    raw_pub.bind(ep.telemetry_addr)
    try:
        with OperatorConsole(OperatorConfig(endpoints=ep, log_csv=csv_path)) as ops:
            time.sleep(0.05)
            raw_pub.send(b"{not valid telemetry")
            time.sleep(0.03)
            ops.step_once(now=0.0)
            assert ops.dropped_telemetry_packets >= 1

            raw_pub.send(_sample_telem().to_bytes())
            time.sleep(0.03)
            _, telem = ops.step_once(now=0.05)
            assert telem is not None
    finally:
        raw_pub.close(linger=0)
        ctx.term()

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 2
    assert "base_height" in rows[0]
    assert rows[1][0] == "5"


def test_operator_does_not_import_mujoco() -> None:
    code = (
        "import sys; import robot_dog.operator; "
        "assert 'mujoco' not in sys.modules, 'mujoco leaked into operator'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_operator_disturbance_pub_roundtrip() -> None:
    ep = _ephemeral_endpoints()
    with (
        OperatorConsole(OperatorConfig(endpoints=ep)) as ops,
        ZmqSubscriber(ep.disturbance_addr, bind=False, conflate=False) as dist_sub,
        ZmqPublisher(ep.telemetry_addr, bind=True) as telem_pub,
    ):
        time.sleep(0.05)
        ops.trigger_shove((0.0, 50.0, 0.0), now=1.0)
        ops.set_friction_scale(0.25, now=1.1)
        assert ops.state.ice_enabled is True
        time.sleep(0.03)
        d1 = dist_sub.recv(DisturbanceCommand, timeout_ms=200)
        d2 = dist_sub.recv(DisturbanceCommand, timeout_ms=200)
        assert d1 is not None and d1.shove_force == (0.0, 50.0, 0.0)
        assert d2 is not None and d2.friction_scale == pytest.approx(0.25)

        telem_pub.send(_sample_telem())
        with pytest.raises(ValueError, match="rate_hz"):
            OperatorConfig(rate_hz=0.0)

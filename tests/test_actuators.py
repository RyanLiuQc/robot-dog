"""Tests for ActuatorBank PD torque clamping and Watchdog fail-safe semantics."""

from __future__ import annotations

import numpy as np
import pytest

from robot_dog.actuators import ActuatorBank, Watchdog
from robot_dog.config import NUM_JOINTS, TORQUE_LIMITS
from robot_dog.protocol import MotorCommand


def _cmd(
    *,
    target_pos: tuple[float, ...] = (0.0,) * NUM_JOINTS,
    kp: tuple[float, ...] = (20.0,) * NUM_JOINTS,
    kd: tuple[float, ...] = (0.5,) * NUM_JOINTS,
    torque_ff: tuple[float, ...] = (0.0,) * NUM_JOINTS,
    enable: bool = True,
) -> MotorCommand:
    return MotorCommand(
        seq=1,
        timestamp=0.0,
        target_pos=target_pos,
        kp=kp,
        kd=kd,
        torque_ff=torque_ff,
        enable=enable,
    )


def test_pd_feedforward_formula_matches_hand_calculation() -> None:
    bank = ActuatorBank()
    q = np.full(NUM_JOINTS, 0.1)
    dq = np.full(NUM_JOINTS, 2.0)
    cmd = _cmd(
        target_pos=(0.3,) * NUM_JOINTS,
        kp=(20.0,) * NUM_JOINTS,
        kd=(0.5,) * NUM_JOINTS,
        torque_ff=(1.25,) * NUM_JOINTS,
    )
    tau = bank.compute_torques(q, dq, cmd, watchdog_ok=True)
    # 20*(0.3 - 0.1) - 0.5*2.0 + 1.25 = 4.0 - 1.0 + 1.25 = 4.25 Nm
    assert np.allclose(tau, 4.25)
    assert bank.saturation_rate == pytest.approx(0.0)


def test_torque_clamping_and_saturation_rate() -> None:
    bank = ActuatorBank()
    q = np.zeros(NUM_JOINTS)
    dq = np.zeros(NUM_JOINTS)
    # Only calf joints (indices 2,5,8,11) have limit 45.43; hip/thigh have 23.7.
    ff = tuple(100.0 if i % 2 == 0 else -100.0 for i in range(NUM_JOINTS))
    cmd = _cmd(kp=(0.0,) * NUM_JOINTS, kd=(0.0,) * NUM_JOINTS, torque_ff=ff)

    tau = bank.compute_torques(q, dq, cmd, watchdog_ok=True)
    for i, limit in enumerate(TORQUE_LIMITS):
        expected = limit if i % 2 == 0 else -limit
        assert tau[i] == pytest.approx(expected)
    assert bank.saturation_rate == pytest.approx(1.0)

    # Half-saturated step (6 of 12 joints) -> cumulative 18/24 = 0.75.
    half_ff = tuple(100.0 if i < 6 else 0.0 for i in range(NUM_JOINTS))
    bank.compute_torques(q, dq, _cmd(torque_ff=half_ff), watchdog_ok=True)
    assert bank.saturation_rate == pytest.approx(18 / 24)


def test_limp_mode_outputs_exact_zeros() -> None:
    bank = ActuatorBank()
    q = np.full(NUM_JOINTS, 0.5)
    dq = np.full(NUM_JOINTS, 1.0)
    cmd = _cmd(torque_ff=(10.0,) * NUM_JOINTS)

    assert np.array_equal(bank.compute_torques(q, dq, None, watchdog_ok=True), np.zeros(NUM_JOINTS))
    assert np.array_equal(bank.compute_torques(q, dq, cmd, watchdog_ok=False), np.zeros(NUM_JOINTS))
    disabled = _cmd(torque_ff=(10.0,) * NUM_JOINTS, enable=False)
    assert np.array_equal(
        bank.compute_torques(q, dq, disabled, watchdog_ok=True), np.zeros(NUM_JOINTS)
    )
    assert bank.total_joint_steps == 0


def test_watchdog_trip_cutoff_latency_and_recovery() -> None:
    wd = Watchdog(timeout_s=0.05)
    assert wd.check(0.0) is False
    assert wd.tripped is False
    assert wd.trip_count == 0

    wd.feed(1.0)
    assert wd.check(1.0) is True
    assert wd.check(1.049) is True
    assert wd.check(1.052) is False
    assert wd.tripped is True
    assert wd.trip_count == 1
    assert wd.last_cutoff_latency_s == pytest.approx(0.052)

    # Repeated stale checks do not double-count the same trip.
    assert wd.check(1.2) is False
    assert wd.trip_count == 1

    # Fresh command clears tripped state; subsequent timeout counts as trip #2.
    wd.feed(2.0)
    assert wd.tripped is False
    assert wd.check(2.01) is True
    assert wd.check(2.06) is False
    assert wd.trip_count == 2
    assert wd.last_cutoff_latency_s == pytest.approx(0.06)


def test_actuator_and_watchdog_validation() -> None:
    with pytest.raises(ValueError, match="timeout_s"):
        Watchdog(timeout_s=0.0)
    with pytest.raises(ValueError, match="timeout_s"):
        Watchdog(timeout_s=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="length 12"):
        ActuatorBank(torque_limits=(20.0,) * 11)
    with pytest.raises(ValueError, match="finite and > 0"):
        ActuatorBank(torque_limits=(0.0,) * 12)


def test_watchdog_fails_closed_on_backward_timestamps() -> None:
    wd = Watchdog(timeout_s=0.05)
    wd.feed(10.0)
    assert wd.check(10.01) is True
    assert wd.check(9.5) is False
    assert wd.tripped is True
    with pytest.raises(ValueError, match="backward"):
        wd.feed(9.0)


def test_actuator_handles_non_finite_state_and_strict_saturation() -> None:
    bank = ActuatorBank()
    exact_limit_cmd = _cmd(
        kp=(0.0,) * NUM_JOINTS,
        kd=(0.0,) * NUM_JOINTS,
        torque_ff=TORQUE_LIMITS,
    )
    tau = bank.compute_torques(
        np.zeros(NUM_JOINTS), np.zeros(NUM_JOINTS), exact_limit_cmd, watchdog_ok=True
    )
    assert np.allclose(tau, TORQUE_LIMITS)
    assert bank.saturation_rate == pytest.approx(0.0)

    q_nan = np.zeros(NUM_JOINTS)
    q_nan[0] = float("nan")
    assert np.array_equal(
        bank.compute_torques(q_nan, np.zeros(NUM_JOINTS), exact_limit_cmd, watchdog_ok=True),
        np.zeros(NUM_JOINTS),
    )

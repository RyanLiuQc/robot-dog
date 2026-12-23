"""Tests for the deterministic multi-seed Go2 robustness benchmark suite."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from robot_dog.benchmark import (
    evaluate_policy_robustness,
    format_markdown_table,
    report_to_dict,
)
from robot_dog.policy import export_standing_onnx


def test_robustness_benchmark_runs_and_guards_static_cot(tmp_path: Path) -> None:
    policy_path = export_standing_onnx(tmp_path / "stand.onnx", hidden_dims=(32, 32))
    report = evaluate_policy_robustness(
        policy_path,
        label="standing_test",
        seeds=2,
        episode_s=1.3,
        kp=40.0,
        kd=1.0,
        noise_enabled=True,
    )
    assert report.policy_label == "standing_test"
    assert len(report.scenarios) == 4
    assert report.onnx_mean_ms > 0.0
    assert report.onnx_p99_ms >= report.onnx_mean_ms

    for sc in report.scenarios:
        assert sc.trials == 2
        assert 0.0 <= sc.survival_rate <= 1.0
        assert math.isfinite(sc.vel_rmse_x)
        assert math.isfinite(sc.vel_rmse_y)
        assert math.isfinite(sc.yaw_rmse)
        assert math.isfinite(sc.mean_base_height)
        assert 0.0 <= sc.torque_saturation_rate <= 1.0
        # Unperturbed standing policy moves < 0.05 m/s so CoT must safely return None.
        if sc.name == "flat_nominal":
            assert sc.cost_of_transport is None

    if report.min_friction_survived is not None:
        assert report.min_friction_survived > 0.0

    md = format_markdown_table([report])
    assert "standing_test" in md
    assert "flat_nominal" in md
    assert "n/a (static)" in md

    serialized = json.dumps(report_to_dict(report))
    assert "push_recovery" in serialized


def test_benchmark_validation() -> None:
    with pytest.raises(ValueError, match="seeds"):
        evaluate_policy_robustness("missing.onnx", seeds=0)
    with pytest.raises(ValueError, match="episode_s"):
        evaluate_policy_robustness("missing.onnx", episode_s=0.0)

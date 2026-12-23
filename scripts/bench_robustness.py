"""Run deterministic multi-seed Go2 robustness benchmarks (supports A/B comparison)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from robot_dog.benchmark import (
    evaluate_policy_robustness,
    format_markdown_table,
    report_to_dict,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed Unitree Go2 SITL robustness benchmark")
    parser.add_argument("--policy", type=Path, required=True, help="Primary policy.onnx path")
    parser.add_argument("--compare", type=Path, default=None, help="Optional A/B policy.onnx path")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--episode-s", type=float, default=3.0)
    parser.add_argument("--kp", type=float, default=None)
    parser.add_argument("--kd", type=float, default=None)
    parser.add_argument("--no-noise", action="store_true")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    reports = [
        evaluate_policy_robustness(
            args.policy,
            seeds=args.seeds,
            episode_s=args.episode_s,
            kp=args.kp,
            kd=args.kd,
            noise_enabled=not args.no_noise,
        )
    ]
    if args.compare is not None:
        reports.append(
            evaluate_policy_robustness(
                args.compare,
                seeds=args.seeds,
                episode_s=args.episode_s,
                kp=args.kp,
                kd=args.kd,
                noise_enabled=not args.no_noise,
            )
        )

    print(format_markdown_table(reports))
    print()
    for rep in reports:
        min_mu = (
            "none"
            if rep.min_friction_survived is None
            else f"{rep.min_friction_survived:.2f}"
        )
        print(
            f"[{rep.policy_label}] kp={rep.kp} kd={rep.kd} DR={rep.domain_randomized} | "
            f"min_mu_survived={min_mu} | "
            f"ONNX mean/P99={rep.onnx_mean_ms:.3f}/{rep.onnx_p99_ms:.3f} ms"
        )

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = [report_to_dict(r) for r in reports]
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote JSON report: {args.json}")


if __name__ == "__main__":
    main()

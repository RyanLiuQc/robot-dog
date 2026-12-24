"""CLI runner for the Unitree Go2 autonomous LiDAR obstacle-course benchmark."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from robot_dog.benchmark import evaluate_navigation_benchmark, format_navigation_markdown_table
from robot_dog.config import MODELS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Go2 autonomous LiDAR navigation")
    parser.add_argument(
        "--policy",
        type=Path,
        default=MODELS_DIR / "go2_policy_trot.onnx",
        help="Path to locomotion ONNX policy",
    )
    parser.add_argument(
        "--recover",
        type=Path,
        default=None,
        help="Optional path to fall-recovery ONNX policy",
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--goal", type=float, nargs=2, default=(5.0, 0.0), metavar=("X", "Y"))
    parser.add_argument("--max-episode-s", type=float, default=22.0)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    rec_path = args.recover
    if rec_path is None:
        default_rec = MODELS_DIR / "go2_policy_recover.onnx"
        if default_rec.is_file():
            rec_path = default_rec

    report = evaluate_navigation_benchmark(
        args.policy,
        recover_policy_path=rec_path,
        seeds=args.seeds,
        goal_xy=(float(args.goal[0]), float(args.goal[1])),
        max_episode_s=args.max_episode_s,
    )
    print(format_navigation_markdown_table(report))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

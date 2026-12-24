"""CLI runner for the Unitree Go2 dual-policy knockdown recovery benchmark."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from robot_dog.benchmark import evaluate_recovery_benchmark, format_recovery_markdown_table
from robot_dog.config import MODELS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Go2 fall-recovery + SkillSupervisor FSM"
    )
    parser.add_argument(
        "--trot",
        type=Path,
        default=MODELS_DIR / "go2_policy_trot.onnx",
        help="Path to locomotion ONNX policy",
    )
    parser.add_argument(
        "--recover",
        type=Path,
        default=MODELS_DIR / "go2_policy_recover.onnx",
        help="Path to fall-recovery ONNX policy",
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    report = evaluate_recovery_benchmark(args.trot, args.recover, seeds=args.seeds)
    print(format_recovery_markdown_table(report))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

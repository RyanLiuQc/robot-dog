"""Offline deterministic replay verifier and HTML/SVG mission scorecard generator."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from robot_dog.config import MODELS_DIR
from robot_dog.recorder import read_bag_header
from robot_dog.replay import (
    replay_controller,
    replay_navigator,
    verify_controller_determinism,
    verify_navigator_determinism,
)
from robot_dog.scorecard import generate_mission_scorecard


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay Go2 flight bag and emit HTML scorecard")
    parser.add_argument("--bag", type=Path, required=True, help="Input .jsonl.gz flight bag")
    parser.add_argument("--policy", type=Path, default=None, help="Locomotion ONNX policy")
    parser.add_argument("--recover", type=Path, default=None, help="Optional recovery ONNX policy")
    parser.add_argument("--goal", type=float, nargs=2, default=None, metavar=("X", "Y"))
    parser.add_argument(
        "--html-out",
        type=Path,
        default=Path("reports/mission_scorecard.html"),
        help="Output self-contained HTML scorecard path",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON summary path")
    args = parser.parse_args()

    header = read_bag_header(args.bag)
    raw_meta = header.get("metadata")
    meta = raw_meta if isinstance(raw_meta, dict) else {}

    policy_path = args.policy
    if policy_path is None:
        meta_pol = meta.get("policy_path")
        if isinstance(meta_pol, str) and meta_pol and Path(meta_pol).is_file():
            policy_path = Path(meta_pol)
        elif (MODELS_DIR / "go2_policy_trot.onnx").is_file():
            policy_path = MODELS_DIR / "go2_policy_trot.onnx"
        else:
            policy_path = MODELS_DIR / "go2_policy_dr.onnx"

    recover_path = args.recover
    if recover_path is None:
        if "recover_policy_path" in meta:
            meta_rec = meta["recover_policy_path"]
            if isinstance(meta_rec, str) and meta_rec and Path(meta_rec).is_file():
                recover_path = Path(meta_rec)
        elif (MODELS_DIR / "go2_policy_recover.onnx").is_file():
            recover_path = MODELS_DIR / "go2_policy_recover.onnx"

    if args.goal is not None:
        goal_xy = (float(args.goal[0]), float(args.goal[1]))
    elif isinstance(meta.get("goal_xy"), str) and "," in meta["goal_xy"]:
        gx_s, gy_s = meta["goal_xy"].split(",", 1)
        goal_xy = (float(gx_s), float(gy_s))
    else:
        goal_xy = (5.0, 0.0)

    ctrl_a = replay_controller(args.bag, policy_path, recover_policy_path=recover_path)
    ctrl_b = replay_controller(args.bag, policy_path, recover_policy_path=recover_path)
    ctrl_diff = verify_controller_determinism(ctrl_a, ctrl_b)
    ctrl_det = ctrl_diff == 0.0

    nav_a = replay_navigator(args.bag, waypoints=(goal_xy,))
    nav_b = replay_navigator(args.bag, waypoints=(goal_xy,))
    nav_det = None
    nav_diff = 0.0
    if nav_a.perception_frames > 0:
        nav_diff = verify_navigator_determinism(nav_a, nav_b)
        nav_det = nav_diff == 0.0

    summary = generate_mission_scorecard(
        args.bag,
        args.html_out,
        ctrl_replay=ctrl_a,
        nav_replay=nav_a if nav_a.perception_frames > 0 else None,
        ctrl_deterministic=ctrl_det,
        nav_deterministic=nav_det,
        goal_xy=goal_xy if nav_a.perception_frames > 0 else None,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(asdict(summary), indent=2, allow_nan=False), encoding="utf-8"
        )

    print(
        f"Scorecard written: {args.html_out} | records={summary.total_records:,} | "
        f"duration={summary.duration_s:.2f}s | dist={summary.distance_traveled_m:.2f}m | "
        f"ctrl_det={ctrl_det} (diff={ctrl_diff:.6f}) | "
        f"nav_det={nav_det} (diff={nav_diff:.6f}) | "
        f"goal_reached={summary.goal_reached}"
    )


if __name__ == "__main__":
    main()

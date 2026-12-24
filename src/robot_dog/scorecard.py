"""Zero-dependency HTML/SVG mission scorecard generator from flight bags.

IMPORTANT: This module MUST NOT import ``mujoco``, ``jax``, or ``matplotlib``.
Generates a self-contained dark-themed HTML report with embedded crisp SVG plots.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass
from pathlib import Path

from robot_dog.config import TORQUE_LIMITS
from robot_dog.protocol import PerceptionFrame, TelemetryFrame, VelocityCommand
from robot_dog.recorder import iter_bag_records, read_bag_header
from robot_dog.replay import ControllerReplayResult, NavigatorReplayResult

_SKILL_COLORS = {
    "IDLE": "#64748b",
    "TROT": "#22c55e",
    "RECOVER": "#f59e0b",
    "ESTOP": "#ef4444",
}


@dataclass(frozen=True)
class MissionSummary:
    """KPI summary extracted from a recorded flight bag and optional replays."""

    bag_path: str
    duration_s: float
    total_records: int
    per_topic_counts: dict[str, int]
    telemetry_frames: int
    mean_base_height_m: float | None
    min_base_height_m: float | None
    peak_torque_nm: float | None
    torque_headroom_pct: float | None
    watchdog_trips: int
    min_friction: float | None
    max_friction: float | None
    distance_traveled_m: float
    goal_reached: bool | None
    replay_controller_deterministic: bool | None
    replay_navigator_deterministic: bool | None
    replay_max_target_diff_rad: float | None
    replay_max_vel_diff: float | None


def _svg_line_chart(
    title: str,
    series: list[tuple[str, str, list[float], list[float]]],
    *,
    width: int = 760,
    height: int = 210,
    ref_line: tuple[float, str, str] | None = None,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 52, 20, 28, 28
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    clean_series: list[tuple[str, str, list[float], list[float]]] = []
    for name, color, xs, ys in series:
        cxs: list[float] = []
        cys: list[float] = []
        for x, y in zip(xs, ys, strict=True):
            if math.isfinite(x) and math.isfinite(y):
                cxs.append(x)
                cys.append(y)
        clean_series.append((name, color, cxs, cys))
    series = clean_series

    all_x = [x for _n, _c, xs, _ys in series for x in xs]
    all_y = [y for _n, _c, _xs, ys in series for y in ys]
    if ref_line is not None and math.isfinite(ref_line[0]):
        all_y.append(ref_line[0])

    if not all_x or not all_y:
        return (
            f'<svg viewBox="0 0 {width} {height}" class="chart">'
            f'<text x="20" y="30" fill="#94a3b8" font-size="13">'
            f"{html.escape(title)} (no data)</text></svg>"
        )

    x_min, x_max = min(all_x), max(all_x)
    y_min, y_max = min(all_y), max(all_y)
    if x_max <= x_min:
        x_max = x_min + 1.0
    if y_max <= y_min:
        y_max = y_min + 1.0
    y_pad = 0.08 * (y_max - y_min)
    y_min -= y_pad
    y_max += y_pad

    def sx(x: float) -> float:
        return pad_l + (x - x_min) / (x_max - x_min) * plot_w

    def sy(y: float) -> float:
        return pad_t + plot_h - (y - y_min) / (y_max - y_min) * plot_h

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" '
        f'aria-label="{html.escape(title)}">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" '
        'fill="#0f172a" stroke="#334155" stroke-width="1"/>',
        f'<text x="{pad_l}" y="18" fill="#e2e8f0" font-size="13" font-weight="600">'
        f"{html.escape(title)}</text>",
    ]

    for frac in (0.0, 0.5, 1.0):
        yv = y_min + frac * (y_max - y_min)
        yp = sy(yv)
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" '
            'stroke="#1e293b" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 6}" y="{yp + 4:.1f}" text-anchor="end" '
            f'fill="#94a3b8" font-size="10">{yv:.2f}</text>'
        )

    if ref_line is not None:
        ry, rcol, rlbl = ref_line
        ryp = sy(ry)
        parts.append(
            f'<line x1="{pad_l}" y1="{ryp:.1f}" x2="{width - pad_r}" y2="{ryp:.1f}" '
            f'stroke="{rcol}" stroke-dasharray="5,4" stroke-width="1.2"/>'
        )
        parts.append(
            f'<text x="{width - pad_r - 4}" y="{ryp - 4:.1f}" text-anchor="end" '
            f'fill="{rcol}" font-size="10">{html.escape(rlbl)}</text>'
        )

    legend_x = pad_l + 220
    for name, color, xs, ys in series:
        if xs and ys:
            pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys, strict=True))
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{pts}"/>'
            )
        parts.append(f'<rect x="{legend_x}" y="8" width="10" height="10" fill="{color}"/>')
        parts.append(
            f'<text x="{legend_x + 14}" y="17" fill="#cbd5e1" font-size="11">'
            f"{html.escape(name)}</text>"
        )
        legend_x += 120

    parts.append(
        f'<text x="{pad_l}" y="{height - 8}" fill="#94a3b8" font-size="10">{x_min:.1f}s</text>'
    )
    parts.append(
        f'<text x="{width - pad_r}" y="{height - 8}" text-anchor="end" '
        f'fill="#94a3b8" font-size="10">{x_max:.1f}s</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_trajectory_map(
    trajectory_xy: list[tuple[float, float]],
    obstacle_pts: list[tuple[float, float]],
    goal_xy: tuple[float, float] | None,
    *,
    width: int = 760,
    height: int = 260,
) -> str:
    trajectory_xy = [p for p in trajectory_xy if math.isfinite(p[0]) and math.isfinite(p[1])]
    obstacle_pts = [p for p in obstacle_pts if math.isfinite(p[0]) and math.isfinite(p[1])]
    if goal_xy is not None and not (math.isfinite(goal_xy[0]) and math.isfinite(goal_xy[1])):
        goal_xy = None
    pad = 36
    all_pts = list(trajectory_xy) + list(obstacle_pts)
    if goal_xy is not None:
        all_pts.append(goal_xy)
    if not all_pts:
        return (
            f'<svg viewBox="0 0 {width} {height}" class="chart">'
            '<text x="20" y="30" fill="#94a3b8" font-size="13">'
            "2D Trajectory &amp; LiDAR Obstacle Map (no perception frames)</text></svg>"
        )

    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    x_min, x_max = min(xs) - 0.5, max(xs) + 0.5
    y_min, y_max = min(ys) - 0.5, max(ys) + 0.5
    span = max(x_max - x_min, y_max - y_min, 1.0)
    scale = min(
        (width - 2 * pad) / max(x_max - x_min, 1.0),
        (height - 2 * pad) / max(y_max - y_min, 1.0),
    )
    cx_w = 0.5 * (x_min + x_max)
    cy_w = 0.5 * (y_min + y_max)
    _ = span

    def sx(x: float) -> float:
        return 0.5 * width + (x - cx_w) * scale

    def sy(y: float) -> float:
        return 0.5 * height - (y - cy_w) * scale

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" '
        'aria-label="2D Trajectory and LiDAR Map">',
        f'<rect x="{pad}" y="{pad}" width="{width - 2 * pad}" height="{height - 2 * pad}" '
        'fill="#0f172a" stroke="#334155" stroke-width="1"/>',
        f'<text x="{pad}" y="22" fill="#e2e8f0" font-size="13" font-weight="600">'
        "2D Trajectory &amp; LiDAR Obstacle Map (world XY)</text>",
    ]
    for ox, oy in obstacle_pts[:: max(1, len(obstacle_pts) // 400)]:
        parts.append(
            f'<circle cx="{sx(ox):.1f}" cy="{sy(oy):.1f}" r="3.2" fill="#f97316" opacity="0.72"/>'
        )
    if trajectory_xy:
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in trajectory_xy)
        parts.append(
            f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.4" points="{pts}"/>'
        )
        x0, y0 = trajectory_xy[0]
        parts.append(f'<circle cx="{sx(x0):.1f}" cy="{sy(y0):.1f}" r="5" fill="#e2e8f0"/>')
    if goal_xy is not None:
        gx, gy = goal_xy
        parts.append(
            f'<circle cx="{sx(gx):.1f}" cy="{sy(gy):.1f}" r="7" '
            'fill="none" stroke="#22c55e" stroke-width="2.5"/>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_fsm_timeline(
    ctrl_replay: ControllerReplayResult | None,
    duration_s: float,
    t_origin: float | None = None,
    *,
    width: int = 760,
    height: int = 86,
) -> str:
    pad_l, pad_r = 52, 20
    bar_w = width - pad_l - pad_r
    if ctrl_replay is None or duration_s <= 0.0:
        return (
            f'<svg viewBox="0 0 {width} {height}" class="chart">'
            '<text x="20" y="32" fill="#94a3b8" font-size="13">'
            "Skill Supervisor FSM Timeline (no controller replay)</text></svg>"
        )

    transitions = ctrl_replay.skill_transitions
    if not transitions:
        segments = [(0.0, duration_s, ctrl_replay.final_skill_state)]
    else:
        t0 = transitions[0].timestamp if t_origin is None else t_origin
        segments = []
        cur_state = transitions[0].from_state.value
        cur_t = 0.0
        for tr in transitions:
            rel_t = min(max(0.0, tr.timestamp - t0), duration_s)
            if rel_t > cur_t:
                segments.append((cur_t, rel_t, cur_state))
            cur_state = tr.to_state.value
            cur_t = rel_t
        segments.append((cur_t, duration_s, cur_state))

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" '
        'aria-label="Skill Supervisor FSM Timeline">',
        f'<text x="{pad_l}" y="20" fill="#e2e8f0" font-size="13" font-weight="600">'
        "Skill Supervisor FSM Timeline</text>",
    ]
    for s_t, e_t, st in segments:
        x = pad_l + (s_t / duration_s) * bar_w
        w = max(1.0, ((e_t - s_t) / duration_s) * bar_w)
        col = _SKILL_COLORS.get(st, "#64748b")
        parts.append(
            f'<rect x="{x:.1f}" y="30" width="{w:.1f}" height="24" fill="{col}">'
            f"<title>{html.escape(st)} ({s_t:.2f}s–{e_t:.2f}s)</title></rect>"
        )
    lx = pad_l
    for st, col in _SKILL_COLORS.items():
        parts.append(f'<rect x="{lx}" y="64" width="10" height="10" fill="{col}"/>')
        parts.append(f'<text x="{lx + 14}" y="73" fill="#cbd5e1" font-size="10">{st}</text>')
        lx += 82
    parts.append("</svg>")
    return "\n".join(parts)


def generate_mission_scorecard(
    bag_path: Path | str,
    html_out: Path | str,
    *,
    ctrl_replay: ControllerReplayResult | None = None,
    nav_replay: NavigatorReplayResult | None = None,
    ctrl_deterministic: bool | None = None,
    nav_deterministic: bool | None = None,
    goal_xy: tuple[float, float] | None = None,
) -> MissionSummary:
    """Generate a self-contained HTML/SVG mission scorecard from a flight bag."""
    bag = Path(bag_path)
    out = Path(html_out)
    header = read_bag_header(bag)

    counts: dict[str, int] = {}
    t_first: float | None = None
    t_last: float | None = None
    telem_t: list[float] = []
    telem_vx: list[float] = []
    telem_h: list[float] = []
    telem_peak_tau: list[float] = []
    telem_peak_util: list[float] = []
    telem_fric: list[float] = []
    wd_trips = 0
    prev_wd = False
    op_cmd_t: list[float] = []
    op_cmd_vx: list[float] = []
    nav_cmd_t: list[float] = []
    nav_cmd_vx: list[float] = []
    perc_traj: list[tuple[float, float]] = []
    perc_hits: list[tuple[float, float]] = []

    for rec in iter_bag_records(bag):
        counts[rec.topic] = counts.get(rec.topic, 0) + 1
        if t_first is None:
            t_first = rec.recv_mono
        t_last = rec.recv_mono
        rel_t = rec.recv_mono - t_first

        if rec.topic == "telemetry":
            try:
                tf = TelemetryFrame.from_bytes(rec.raw_bytes)
            except ValueError:
                continue
            telem_t.append(rel_t)
            telem_vx.append(float(math.hypot(tf.base_linvel[0], tf.base_linvel[1])))
            telem_h.append(tf.base_height)
            telem_peak_tau.append(max(abs(v) for v in tf.joint_torques))
            telem_peak_util.append(
                max(
                    abs(v) / lim
                    for v, lim in zip(tf.joint_torques, TORQUE_LIMITS, strict=True)
                )
            )
            telem_fric.append(tf.active_friction)
            if tf.watchdog_tripped and not prev_wd:
                wd_trips += 1
            prev_wd = tf.watchdog_tripped
        elif rec.topic == "operator":
            try:
                vc = VelocityCommand.from_bytes(rec.raw_bytes)
            except ValueError:
                continue
            op_cmd_t.append(rel_t)
            op_cmd_vx.append(vc.vx)
        elif rec.topic == "nav_cmd":
            try:
                vc = VelocityCommand.from_bytes(rec.raw_bytes)
            except ValueError:
                continue
            nav_cmd_t.append(rel_t)
            nav_cmd_vx.append(vc.vx)
        elif rec.topic == "perception":
            try:
                pf = PerceptionFrame.from_bytes(rec.raw_bytes)
            except ValueError:
                continue
            perc_traj.append(pf.pose_xy)
            if nav_replay is None:
                rx, ry = pf.pose_xy
                for i, r in enumerate(pf.lidar_ranges):
                    if r < pf.lidar_max_range - 0.05:
                        ang = pf.pose_yaw + pf.lidar_angle_min + i * pf.lidar_angle_increment
                        perc_hits.append((rx + r * math.cos(ang), ry + r * math.sin(ang)))

    duration_s = 0.0 if (t_first is None or t_last is None) else max(0.0, t_last - t_first)
    total_records = sum(counts.values())
    traj = (
        list(nav_replay.trajectory_xy)
        if (nav_replay and nav_replay.trajectory_xy)
        else perc_traj
    )
    obs_pts = list(nav_replay.obstacle_points_xy) if nav_replay else perc_hits

    dist_traveled = 0.0
    for i in range(1, len(traj)):
        dist_traveled += math.hypot(traj[i][0] - traj[i - 1][0], traj[i][1] - traj[i - 1][1])

    peak_tau = max(telem_peak_tau) if telem_peak_tau else None
    peak_util = max(telem_peak_util) if telem_peak_util else None
    headroom_pct = (
        None
        if peak_util is None or not math.isfinite(peak_util)
        else max(0.0, (1.0 - peak_util) * 100.0)
    )

    summary = MissionSummary(
        bag_path=str(bag),
        duration_s=duration_s,
        total_records=total_records,
        per_topic_counts=counts,
        telemetry_frames=len(telem_t),
        mean_base_height_m=(sum(telem_h) / len(telem_h)) if telem_h else None,
        min_base_height_m=min(telem_h) if telem_h else None,
        peak_torque_nm=peak_tau,
        torque_headroom_pct=headroom_pct,
        watchdog_trips=wd_trips,
        min_friction=min(telem_fric) if telem_fric else None,
        max_friction=max(telem_fric) if telem_fric else None,
        distance_traveled_m=dist_traveled,
        goal_reached=None if nav_replay is None else nav_replay.goal_reached,
        replay_controller_deterministic=ctrl_deterministic,
        replay_navigator_deterministic=nav_deterministic,
        replay_max_target_diff_rad=(
            None if ctrl_replay is None else ctrl_replay.max_target_diff_rad
        ),
        replay_max_vel_diff=None if nav_replay is None else nav_replay.max_vel_diff,
    )

    map_svg = _svg_trajectory_map(traj, obs_pts, goal_xy)
    vel_svg = _svg_line_chart(
        "Speed Tracking & Base Height",
        [
            ("Actual |v| (m/s)", "#38bdf8", telem_t, telem_vx),
            ("Nav vx (m/s)", "#f59e0b", nav_cmd_t, nav_cmd_vx),
            ("Op vx (m/s)", "#f43f5e", op_cmd_t, op_cmd_vx),
            ("Height (m)", "#22c55e", telem_t, telem_h),
        ],
    )
    tau_svg = _svg_line_chart(
        "Peak Joint Torque Utilization vs Per-Joint Limit (%)",
        [("Peak Util (%)", "#a855f7", telem_t, [u * 100.0 for u in telem_peak_util])],
        ref_line=(100.0, "#ef4444", "100% joint limit"),
    )
    fsm_svg = _svg_fsm_timeline(ctrl_replay, duration_s, t_origin=t_first)

    def _fmt_opt(val: float | None, suffix: str = "") -> str:
        return "n/a" if val is None else f"{val:.2f}{suffix}"

    raw_meta = header.get("metadata")
    meta_dict = raw_meta if isinstance(raw_meta, dict) else {}
    topic_rows = "\n".join(
        f"<tr><td>{html.escape(t)}</td><td>{c:,}</td>"
        f"<td>{(c / duration_s if duration_s > 0 else 0.0):.1f} Hz</td></tr>"
        for t, c in sorted(counts.items())
    )
    meta_rows = "\n".join(
        f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>"
        for k, v in sorted(meta_dict.items())
    )
    det_ctrl = (
        "n/a"
        if ctrl_deterministic is None
        else ("PASS (0.0 rad)" if ctrl_deterministic else "FAIL")
    )
    det_nav = (
        "n/a" if nav_deterministic is None else ("PASS (0.0 m/s)" if nav_deterministic else "FAIL")
    )

    meta_table = (
        "<table><thead><tr><th>Metadata</th><th>Value</th></tr></thead>"
        f"<tbody>{meta_rows}</tbody></table>"
        if meta_rows
        else ""
    )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Go2 SITL Mission Scorecard</title>
<style>
  body {{ background:#020617; color:#e2e8f0; font-family:ui-sans-serif,system-ui,sans-serif;
          margin:0; padding:24px; }}
  .wrap {{ max-width:920px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:22px; }}
  .sub {{ color:#94a3b8; font-size:13px; margin-bottom:20px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:20px; }}
  .kpi {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:12px; }}
  .kpi .lbl {{ color:#94a3b8; font-size:11px; text-transform:uppercase; letter-spacing:.04em; }}
  .kpi .val {{ font-size:20px; font-weight:700; margin-top:4px; }}
  .chart {{ width:100%; background:#0b1220; border:1px solid #1e293b; border-radius:10px;
            margin-bottom:16px; display:block; }}
  table {{ width:100%; border-collapse:collapse; background:#0f172a; border-radius:10px;
           overflow:hidden; margin-bottom:16px; font-size:13px; }}
  th, td {{ padding:8px 12px; border-bottom:1px solid #1e293b; text-align:left; }}
  th {{ color:#94a3b8; font-weight:600; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Unitree Go2 SITL Mission Scorecard</h1>
  <div class="sub">Bag: <code>{html.escape(str(bag))}</code> &middot;
    Duration: {duration_s:.2f} s &middot; Records: {total_records:,}</div>
  <div class="kpis">
    <div class="kpi"><div class="lbl">Distance</div>
      <div class="val">{dist_traveled:.2f} m</div></div>
    <div class="kpi"><div class="lbl">Peak Torque</div>
      <div class="val">{_fmt_opt(peak_tau, " Nm")}</div></div>
    <div class="kpi"><div class="lbl">Watchdog Trips</div>
      <div class="val">{wd_trips}</div></div>
    <div class="kpi"><div class="lbl">Mean Height</div>
      <div class="val">{_fmt_opt(summary.mean_base_height_m, " m")}</div></div>
    <div class="kpi"><div class="lbl">Ctrl Determinism</div><div class="val">{det_ctrl}</div></div>
    <div class="kpi"><div class="lbl">Nav Determinism</div><div class="val">{det_nav}</div></div>
    <div class="kpi"><div class="lbl">Torque Headroom</div>
      <div class="val">{_fmt_opt(headroom_pct, "%")}</div></div>
    <div class="kpi"><div class="lbl">Goal Reached</div>
      <div class="val">{"n/a" if summary.goal_reached is None else summary.goal_reached}</div></div>
  </div>
  {map_svg}
  {vel_svg}
  {tau_svg}
  {fsm_svg}
  <table>
    <thead><tr><th>Topic</th><th>Frames</th><th>Avg Rate</th></tr></thead>
    <tbody>{topic_rows}</tbody>
  </table>
  {meta_table}
</div>
</body>
</html>
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return summary

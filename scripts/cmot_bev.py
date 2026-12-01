#!/usr/bin/env python
"""Build and render metric BEV replays from CMOT annotations.

    python scripts/cmot_bev.py --sequence 0001 --calibrate-only
    python scripts/cmot_bev.py --sequence 0001

The calibration overlay projects the fitted BEV grid, the road/walkable
polygons, and the vehicle rectangles back onto a source frame, so the
homography and scale can be checked before rendering the full replay.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Polygon

from construction_nav.data.cmot import (
    CmotCalibration,
    CmotReplay,
    ReplayEnv,
    apply_vehicle_quads,
    build_replay,
    class_name,
    fit_scale,
    load_sequence,
    validate_vehicle_quads,
)
from construction_nav.planner import FixedRadiusPlanner
from construction_nav.render import STYLE, draw_hazard_field

CLASS_COLORS = {
    1: "#e74c3c",
    2: "#e67e22",
    3: "#95a5a6",
    4: "#3498db",
    5: "#2ecc71",
    6: "#f1c40f",
    7: "#9b59b6",
    8: "#1abc9c",
    9: "#34495e",
    10: "#d35400",
}


def _extract_frame(video: Path, time_s: float, out_path: Path) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{time_s:g}",
            "-i",
            str(video),
            "-frames:v",
            "1",
            str(out_path),
        ],
        check=True,
    )
    return out_path


def _rectangle(pos, heading, footprint):
    length, width = footprint
    forward = np.asarray(heading, dtype=float)
    forward = forward / max(np.linalg.norm(forward), 1e-9)
    side = np.array([-forward[1], forward[0]])
    corners = np.array(
        [
            pos - forward * length / 2 - side * width / 2,
            pos - forward * length / 2 + side * width / 2,
            pos + forward * length / 2 + side * width / 2,
            pos + forward * length / 2 - side * width / 2,
        ]
    )
    return corners


def calibration_overlay(
    sequence,
    replay: CmotReplay,
    out_path: Path,
    time_s: float,
    scale_stats: dict,
) -> Path:
    """Project the BEV grid, road polygons, and vehicle rectangles onto a frame."""
    frame_index = int(round(time_s / replay.dt))
    frame_index = int(np.clip(frame_index, 0, len(replay) - 1))
    with tempfile.TemporaryDirectory(prefix="cmot_overlay_") as tmp:
        frame = _extract_frame(sequence.video, time_s, Path(tmp) / "frame.png")
        image = plt.imread(frame)

    fig, ax = plt.subplots(figsize=(14, 14 * image.shape[0] / image.shape[1]), dpi=140)
    ax.imshow(image)
    ax.set_xlim(0, sequence.width)
    ax.set_ylim(sequence.height, 0)

    # Metric grid in the final BEV frame, projected back to the source image.
    arena = replay.arena_size
    for value in np.arange(0.0, arena + 1e-6, 5.0):
        for p0, p1 in (
            ([value, 0.0], [value, arena]),
            ([0.0, value], [arena, value]),
        ):
            points = replay.from_bev(np.array([p0, p1]))
            ax.plot(
                points[:, 0], points[:, 1],
                color="cyan", linewidth=0.5, alpha=0.55, zorder=8,
            )

    for polygon in replay.road_polygons:
        points = replay.from_bev(polygon)
        ax.add_patch(
            Polygon(points, closed=True, fill=False, edgecolor="deepskyblue",
                    linewidth=2.0, zorder=9)
        )
    for polygon in replay.walkable_polygons:
        points = replay.from_bev(polygon)
        ax.add_patch(
            Polygon(points, closed=True, fill=False, edgecolor="lime",
                    linewidth=1.5, linestyle="--", zorder=9)
        )

    route = replay.from_bev(replay.robot_route)
    ax.plot(route[:, 0], route[:, 1], color="magenta", linewidth=2.0,
            marker="o", markersize=3, zorder=10, label="robot route")

    frame_agents = replay.agents_at(frame_index)
    for agent in frame_agents:
        if agent.kind == "vehicle" and agent.footprint is not None:
            corners = _rectangle(agent.pos, agent.heading, agent.footprint)
            image_corners = replay.from_bev(corners)
            color = CLASS_COLORS.get(agent.class_id, "white")
            ax.add_patch(
                Polygon(image_corners, closed=True, fill=False, edgecolor=color,
                        linewidth=2.0, zorder=11)
            )
            ax.annotate(
                f"{class_name(agent.class_id)} #{agent.source_id}",
                image_corners.mean(axis=0), color=color, fontsize=8,
                ha="center", va="center", zorder=12,
                bbox=dict(facecolor="black", alpha=0.45, pad=1.0, edgecolor="none"),
            )
        else:
            point = replay.from_bev(agent.pos.reshape(1, 2))[0]
            ax.scatter(point[0], point[1], s=14, color=CLASS_COLORS.get(
                agent.class_id, "white"), edgecolor="black", linewidth=0.4, zorder=11)

    ax.set_title(
        f"{sequence.seq_id} calibration - t={time_s:.1f}s, "
        f"{len(frame_agents)} tracks, scale x{scale_stats.get('factor', 1.0):.3f}, "
        f"arena {arena:.1f} m"
    )
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _replay_background(ax, replay: CmotReplay) -> None:
    draw_hazard_field(ax, replay.arena_size)
    for area in replay.road_areas():
        ax.add_patch(
            Polygon(
                area.polygon,
                closed=True,
                facecolor=STYLE["road"]["face"] if area.kind == "road" else STYLE["walkable"]["face"],
                edgecolor=STYLE["road"]["edge"],
                linewidth=0.8,
                zorder=1.2,
            )
        )
    route = replay.robot_route
    goals = replay.goal_indices or [len(route) - 1]
    valid = [index for index in goals if 0 <= index < len(route)]
    if valid:
        route = route[: max(valid) + 1]
    ax.plot(route[:, 0], route[:, 1], linestyle=(0, (4, 4)), color="#f1c40f",
            linewidth=1.4, zorder=4)
    for order, index in enumerate(goals):
        if not 0 <= index < len(route):
            continue
        final = order == len(goals) - 1
        ax.plot(route[index, 0], route[index, 1], marker="*",
                markersize=16 if final else 11,
                markerfacecolor="#f1c40f", markeredgecolor="black", zorder=5)
        if not final:
            ax.annotate(f"goal {order + 1}", route[index], xytext=(4, 4),
                        textcoords="offset points", fontsize=8, color="#f1c40f")
    ax.set_xlim(0, replay.arena_size)
    ax.set_ylim(0, replay.arena_size)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


def animate_replay(
    replay: CmotReplay,
    out_path: Path,
    robot_path: np.ndarray | None = None,
    fps: float = 5.0,
    metrics: dict | None = None,
) -> Path:
    """Render the full replay to a GIF, optionally with the robot trajectory."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required for the full-clip GIF")

    step = max(1, int(round(1.0 / (fps * replay.dt))))
    total_frames = max(
        len(replay), len(robot_path) if robot_path is not None else 0
    )
    frame_indices = list(range(0, total_frames, step))

    fig, ax = plt.subplots(figsize=(8, 8))
    _replay_background(ax, replay)

    # One artist per track; hidden when inactive.
    human_artists = {}
    vehicle_artists = {}
    for index, kind in enumerate(replay.kinds):
        if kind == "human":
            artist = Circle((0, 0), 0.22, facecolor="#1f6feb", edgecolor="none", zorder=7)
        else:
            artist = Polygon(np.zeros((4, 2)), closed=True,
                             facecolor="#d2762b", edgecolor="black",
                             linewidth=0.4, zorder=7)
        ax.add_patch(artist)
        if kind == "human":
            human_artists[index] = artist
        else:
            vehicle_artists[index] = artist
    robot_artist = Circle((0, 0), 0.25, facecolor=STYLE["robot_color"],
                          edgecolor="black", linewidth=0.6, zorder=9)
    ax.add_patch(robot_artist)
    (trail,) = ax.plot([], [], color=STYLE["robot_color"], linewidth=1.2, alpha=0.7, zorder=8)
    title = ax.set_title("t = 0.0 s", fontsize=10)

    final = replay.final_state()

    def update(frame_number):
        frame = frame_indices[frame_number]
        # Hold the last observed poses on the final replay frame too; some
        # tracks end before the clip, and the raw last frame can be empty.
        held = frame >= len(replay) - 1
        for index, artist in human_artists.items():
            visible = (
                final["active"][index]
                if held
                else bool(replay.active[frame, index])
            )
            position = (
                final["positions"][index]
                if held
                else replay.positions[frame, index]
            )
            if visible:
                artist.set_center(position)
                artist.set_visible(True)
            else:
                artist.set_visible(False)
        for index, artist in vehicle_artists.items():
            visible = (
                final["active"][index]
                if held
                else bool(replay.active[frame, index])
            )
            if visible:
                footprint = replay.footprints[index] or (4.0, 2.0)
                position = (
                    final["positions"][index]
                    if held
                    else replay.positions[frame, index]
                )
                heading = (
                    final["headings"][index]
                    if held
                    else replay.headings[frame, index]
                )
                artist.set_xy(_rectangle(position, heading, footprint))
                artist.set_visible(True)
            else:
                artist.set_visible(False)
        if robot_path is not None and len(robot_path):
            position = robot_path[min(frame, len(robot_path) - 1)]
            robot_artist.set_center(position)
            trail.set_data(robot_path[: min(frame + 1, len(robot_path)), 0],
                           robot_path[: min(frame + 1, len(robot_path)), 1])
        n_active = int(
            final["active"].sum() if held else replay.active[frame].sum()
        )
        title.set_text(
            f"{replay.sequence}  t={frame * replay.dt:5.1f}s  "
            f"active={n_active}"
            + (
                f"  J={metrics['J']:.1f}" if metrics else ""
            )
        )
        return []

    anim = FuncAnimation(fig, update, frames=len(frame_indices), interval=1000 / fps,
                         blit=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out_path


def _save_replay(
    replay: CmotReplay,
    out_dir: Path,
    robot_path: np.ndarray | None,
    metrics: dict,
    scale_stats: dict,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / "replay.npz"

    def _flatten(polygons):
        offsets = [0]
        for polygon in polygons:
            offsets.append(offsets[-1] + len(polygon))
        return (
            np.vstack(polygons) if polygons else np.zeros((0, 2)),
            np.asarray(offsets, dtype=np.int32),
        )

    road_points, road_offsets = _flatten(replay.road_polygons)
    walkable_points, walkable_offsets = _flatten(replay.walkable_polygons)
    final = replay.final_state()
    np.savez_compressed(
        npz,
        positions=replay.positions,
        headings=replay.headings,
        speeds=replay.speeds,
        states=replay.states.astype(str),
        active=replay.active,
        times=replay.times,
        track_ids=replay.track_ids,
        classes=replay.classes,
        kinds=np.asarray(replay.kinds),
        footprints=np.asarray([fp if fp is not None else (np.nan, np.nan) for fp in replay.footprints]),
        road_points=road_points,
        road_offsets=road_offsets,
        walkable_points=walkable_points,
        walkable_offsets=walkable_offsets,
        robot_route=replay.robot_route,
        robot_path=np.asarray(robot_path) if robot_path is not None else np.zeros((0, 2)),
        final_positions=final["positions"],
        final_headings=final["headings"],
        final_speeds=final["speeds"],
        final_states=final["states"].astype(str),
        final_active=final["active"],
        arena_size=np.asarray(replay.arena_size),
        origin=replay.origin,
        orientation=replay.orientation,
        dt=np.asarray(replay.dt),
        fps=np.asarray(replay.fps),
    )
    metadata = {
        "sequence": replay.sequence,
        "split": replay.split,
        "fps": replay.fps,
        "dt": replay.dt,
        "arena_size": replay.arena_size,
        "origin": replay.origin.tolist(),
        "calibration": replay.calibration.to_json(),
        "scale_fit": scale_stats,
        "metrics": metrics,
        "open_loop_note": "Recorded agents are pinned to measured poses; they do not react to the robot.",
    }
    json_path = out_dir / "replay.json"
    json_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return npz, json_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", default="0001")
    parser.add_argument("--split", default="test")
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/cmot")
    parser.add_argument("--configs", type=Path, default=ROOT / "configs/cmot")
    parser.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help="browser-annotator JSON; overrides --configs and skips scale fitting",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/cmot")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    parser.add_argument("--dt", type=float, default=0.2)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--time", type=float, default=5.0, help="overlay time [s]")
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--no-scale-fit", action="store_true")
    parser.add_argument(
        "--scale-factor",
        type=float,
        default=1.0,
        help="multiply the calibration scale (e.g. from vehicle-quad residuals)",
    )
    parser.add_argument("--no-robot", action="store_true")
    parser.add_argument(
        "--extra-seconds",
        type=float,
        default=30.0,
        help="continue the robot after the clip with the last agent poses frozen",
    )
    args = parser.parse_args()

    sequence = load_sequence(args.data, args.split, args.sequence)
    if args.annotations is not None:
        calibration = CmotCalibration.from_annotation(args.annotations)
        scale_stats = {"factor": 1.0, "samples": 0, "source": "annotation"}
    else:
        calibration = CmotCalibration.from_path(
            args.configs / f"{args.sequence}.json"
        )
        if not args.no_scale_fit:
            calibration, scale_stats = fit_scale(sequence, calibration)
        else:
            scale_stats = {
                "factor": 1.0,
                "samples": 0,
                "note": "scale fitting disabled",
            }

    if args.scale_factor != 1.0:
        calibration.scale *= args.scale_factor
        calibration.road_width *= args.scale_factor
        scale_stats["scale_factor"] = args.scale_factor
        scale_stats["factor"] = scale_stats.get("factor", 1.0) * args.scale_factor

    if args.annotations is not None:
        quads = validate_vehicle_quads(calibration, args.annotations)
        if quads:
            print("vehicle ground-quad check:")
            for row in quads:
                print(
                    f"  #{row['track_id']} {row['class']}: "
                    f"{row['length_m']:.1f} x {row['width_m']:.1f} m "
                    f"(prior {row['prior_length']} x {row['prior_width']})"
                )

    replay = build_replay(sequence, calibration, dt=args.dt)
    if args.annotations is not None:
        corrected = apply_vehicle_quads(replay, args.annotations)
        if corrected:
            print(f"aligned annotated tracks: {corrected}")
    print(
        f"{args.sequence}: {len(replay)} frames, {len(replay.track_ids)} tracks, "
        f"arena {replay.arena_size:.1f} m, calibration scale x{calibration.scale:.3f}"
    )

    overlay = calibration_overlay(
        sequence, replay, args.figures / f"cmot_{args.sequence}_calibration.png",
        args.time, scale_stats,
    )
    print(f"wrote {overlay}")
    if args.calibrate_only:
        return 0

    robot_path = None
    metrics: dict = {}
    if not args.no_robot:
        env = ReplayEnv(replay)
        planner = FixedRadiusPlanner(use_oracle=False)
        extra_steps = int(round(args.extra_seconds / replay.dt))
        path = [env.robot.pos.copy()]
        for _ in range(len(replay) - 1 + extra_steps):
            info = env.step(planner(env))
            path.append(env.robot.pos.copy())
            if info.robot_reached_goal and not env.advance_robot_goal():
                break
        robot_path = np.asarray(path)
        metrics = {
            "steps": len(path) - 1,
            "replay_steps": len(replay) - 1,
            "robot_steps": len(path) - 1,
            "extra_seconds": args.extra_seconds,
            "reached_goal": bool(info.robot_reached_goal),
            "goals_reached": env.robot.goals_reached,
            "n_goals": len(env.robot.goals),
            "travel_time": env.travel_time,
            "freeze_time": env.freeze_time,
            "intrusion_integral": env.intrusion_integral,
            "offroad_integral": env.offroad_integral,
            "offroad_time": env.offroad_time,
            "safety_time": env.safety_time,
            "blindspot_time": env.blindspot_time,
            "seen_time": env.seen_time,
            "n_collision_steps": env.n_collision_steps,
            "n_collision_events": env.n_collision_events,
            "min_h_S": float(env.min_h_S_run),
            "min_h_C": float(env.min_h_C_run),
            "J": env.J,
        }
        print("robot:", json.dumps(metrics, indent=2))

    out_dir = args.out / args.sequence
    npz, metadata = _save_replay(replay, out_dir, robot_path, metrics, scale_stats)
    print(f"wrote {npz} and {metadata}")

    gif = animate_replay(
        replay,
        args.figures / f"cmot_{args.sequence}_bev.gif",
        robot_path=robot_path,
        fps=args.fps,
        metrics=metrics,
    )
    print(f"wrote {gif}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

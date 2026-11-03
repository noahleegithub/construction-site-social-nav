"""CMOT BEV conversion: homography, replay construction, and replay loop."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from construction_nav import config as C
from construction_nav.data.cmot import (
    CmotCalibration,
    CmotSequence,
    ReplayEnv,
    _route_heading,
    apply_vehicle_quads,
    build_replay,
    class_kind,
    class_name,
    fit_scale,
    homography,
    project,
    validate_vehicle_quads,
)


def _calibration() -> CmotCalibration:
    return CmotCalibration(
        sequence="test",
        image_size=(100, 100),
        ground_points=np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float),
        world_points=np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float),
        road_polygons=[np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)],
        robot_route=np.array([[10, 90], [90, 10]], float),
        road_width=3.0,
    )


def _sequence() -> CmotSequence:
    rows = {}
    for frame in range(1, 51):
        rows[frame] = [
            {
                "frame": frame,
                "id": 1,
                "box": (10.0, 10.0, 5.0, 10.0),
                "class_id": 1,
                "conf": 1.0,
                "visibility": 1.0,
            },
            {
                "frame": frame,
                "id": 2,
                "box": (20.0, 20.0, 10.0, 10.0),
                "class_id": 6,
                "conf": 1.0,
                "visibility": 1.0,
            },
        ]
    return CmotSequence(
        seq_id="test",
        split="test",
        video=Path("test.mp4"),
        fps=25.0,
        width=100,
        height=100,
        frames=50,
        rows=rows,
    )


def test_homography_round_trip():
    matrix = homography(
        [[0, 0], [100, 0], [100, 100], [0, 100]],
        [[0, 0], [10, 0], [10, 10], [0, 10]],
    )
    projected = project(matrix, [[25, 50], [0, 0], [100, 100]])
    assert np.allclose(projected, [[2.5, 5.0], [0.0, 0.0], [10.0, 10.0]])
    back = project(np.linalg.inv(matrix), projected)
    assert np.allclose(back, [[25, 50], [0, 0], [100, 100]])


def test_class_mapping():
    assert class_kind(1) == "human"
    assert class_kind(2) == "human"
    assert class_kind(3) == "static"
    assert class_kind(6) == "vehicle"
    assert class_name(4) == "PC-truck"
    assert class_name(10) == "roller"


def test_route_heading():
    heading = _route_heading(np.array([[0.0, 0.0], [10.0, 0.0]]), np.array([5.0, 2.0]))
    assert np.allclose(heading, [1.0, 0.0])


def test_build_replay_and_scene():
    replay = build_replay(_sequence(), _calibration(), dt=0.2, margin=0.5)
    assert len(replay) == 11
    assert replay.positions.shape == (11, 2, 2)
    assert replay.active.any()
    assert replay.kinds == ["human", "vehicle"]
    assert replay.footprints[0] is None
    assert replay.footprints[1] == (9.0, 2.5)
    assert replay.arena_size > 0

    scene = replay.to_scene(0)
    assert len(scene.agents) == 2
    assert len(scene.nodes) == 2
    assert len(scene.highways) == 1
    assert len(scene.road_areas) == 1
    assert scene.road_areas[0].kind == "road"
    assert scene.agents[1].footprint == (9.0, 2.5)
    assert scene.agents[1].source_id == 2


def test_replay_env_advances_robot():
    replay = build_replay(_sequence(), _calibration(), dt=0.2, margin=0.5)
    env = ReplayEnv(replay)
    observation = env.observe()
    assert observation.histories.shape == (2, C.HISTORY_STEPS, 2)

    info = env.step((0.2, 0.0))
    assert env.frame == 1
    assert env.t == env.dt
    assert np.isfinite(info.min_h_S)
    assert np.isfinite(env.J)


def test_fit_scale_reports_samples():
    calibration, stats = fit_scale(_sequence(), _calibration())
    assert stats["samples"] > 0
    assert calibration.scale > 0


def test_from_annotation_and_quad_check(tmp_path):
    path = tmp_path / "0001_annotations.json"
    path.write_text(
        json.dumps(
            {
                "sequence": "0001",
                "frame_time_s": 5.0,
                "image_size": [100, 100],
                "calibration": {
                    "points": [[0, 0], [100, 0], [100, 100], [0, 100]],
                    "width_m": 10.0,
                    "height_m": 10.0,
                },
                "road_polygons": [[[0, 0], [100, 0], [100, 100], [0, 100]]],
                "walkable_polygons": [],
                "vehicles": [
                    {
                        "track_id": 2,
                        "class": "mixer",
                        "corners": [[5, 5], [30, 5], [30, 95], [5, 95]],
                    }
                ],
                "route": [[10, 90], [90, 10]],
            }
        ),
        encoding="utf-8",
    )
    calibration = CmotCalibration.from_annotation(path)
    assert calibration.scale == 1.0
    assert np.allclose(
        project(calibration.matrix(), [[0, 0], [100, 100]]),
        [[0.0, 0.0], [10.0, 10.0]],
    )
    rows = validate_vehicle_quads(calibration, path)
    assert len(rows) == 1
    assert rows[0]["class"] == "mixer"
    assert np.isclose(rows[0]["width_m"], 2.5)
    assert np.isclose(rows[0]["length_m"], 9.0)


def test_apply_vehicle_quads_offsets_track(tmp_path):
    path = tmp_path / "annotations.json"
    path.write_text(
        json.dumps(
            {
                "sequence": "test",
                "frame_time_s": 1.0,
                "vehicles": [
                    {
                        "track_id": 2,
                        "class": "mixer",
                        "corners": [[15, 15], [25, 15], [25, 25], [15, 25]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    replay = build_replay(_sequence(), _calibration(), dt=0.2, margin=0.5)
    before = replay.positions[5, 1].copy()
    heading_before = replay.headings[5, 1].copy()
    corrected = apply_vehicle_quads(replay, path)
    assert corrected == [2]
    assert np.allclose(replay.positions[5, 1] - before, [-0.5, 0.5], atol=1e-6)
    # Orientation follows the smoothed track, not the quad.
    assert np.allclose(replay.headings[5, 1], heading_before)
    assert np.isclose(np.linalg.norm(replay.headings[5, 1]), 1.0)


def test_orientation_round_trip():
    replay = build_replay(_sequence(), _calibration(), dt=0.2, margin=0.5)
    assert replay.orientation.shape == (2, 2)
    assert np.isclose(abs(np.linalg.det(replay.orientation)), 1.0)
    points = np.array([[2.0, 3.0], [5.0, 1.0]])
    image = replay.from_bev(points)
    back = (
        project(replay.calibration.matrix(), image) * replay.calibration.scale
    ) @ replay.orientation - replay.origin
    assert np.allclose(back, points, atol=1e-6)


def test_final_state_holds_last_pose():
    replay = build_replay(_sequence(), _calibration(), dt=0.2, margin=0.5)
    final = replay.final_state()
    assert final["active"].all()
    assert len(replay.final_agents()) == 2
    last = np.where(replay.active[:, 0])[0][-1]
    assert np.allclose(final["positions"][0], replay.positions[last, 0])

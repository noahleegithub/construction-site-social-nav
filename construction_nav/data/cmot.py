"""Convert CMOT MOT annotations into metric BEV replays.

The CMOT clips are static, elevated views of construction sites. A ground-plane
homography maps image pixels to a local BEV frame in metres. Because the sites
were not surveyed, the homography is fitted with four approximate ground points
and then scaled so projected vehicle footprints match standard class sizes; the
workers are used as a sanity check.

The replay keeps a fixed track order and an ``active`` mask, so a track that
starts late or leaves early does not renumber the others.
"""

from __future__ import annotations

import configparser
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from construction_nav import config as C
from construction_nav.dynamics import unicycle_step
from construction_nav.entities import Agent, Highway, Node, RoadArea, Robot, Scene
from construction_nav.env import Observation, StepInfo
from construction_nav.map import RoadMap
from construction_nav.metrics import safety_deficit
from construction_nav.perception import (
    BLIND,
    SEEN,
    default_profile,
    visibility_state,
)

# ---------------------------------------------------------------------------
# CMOT taxonomy and size priors (metres)
# ---------------------------------------------------------------------------

CLASS_NAMES = {
    1: "people-helmet",
    2: "people-no-helmet",
    3: "PC",
    4: "PC-truck",
    5: "dump-truck",
    6: "mixer",
    7: "excavator",
    8: "wheel-loader",
    9: "dozer",
    10: "roller",
}

HUMAN_CLASSES = frozenset({1, 2})
VEHICLE_CLASSES = frozenset({4, 5, 6, 7, 8, 9, 10})

#: ``(length, width)`` priors for the equipment classes.
VEHICLE_DIMENSIONS: dict[str, tuple[float, float]] = {
    "PC-truck": (12.0, 2.5),
    "dump-truck": (7.5, 2.5),
    "mixer": (9.0, 2.5),
    "excavator": (7.5, 3.0),
    "wheel-loader": (7.0, 2.8),
    "dozer": (5.5, 3.0),
    "roller": (5.0, 2.0),
}

HUMAN_D_S = 0.4
HUMAN_D_C = 1.2


def class_name(class_id: int) -> str:
    return CLASS_NAMES.get(int(class_id), f"class-{class_id}")


def class_kind(class_id: int) -> str:
    class_id = int(class_id)
    if class_id in HUMAN_CLASSES:
        return "human"
    if class_id in VEHICLE_CLASSES:
        return "vehicle"
    return "static"


# ---------------------------------------------------------------------------
# Homography
# ---------------------------------------------------------------------------


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Direct linear transform from 4+ image points to 4+ world points."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise ValueError("src and dst must both be (N, 2) with N >= 4")
    if len(src) < 4:
        raise ValueError("at least four correspondences are required")
    rows = []
    for (x, y), (X, Y) in zip(src, dst):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, X * x, X * y, X])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, Y * x, Y * y, Y])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h = vt[-1].reshape(3, 3)
    if abs(h[2, 2]) < 1e-12:
        raise np.linalg.LinAlgError("degenerate homography")
    return h / h[2, 2]


def project(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to ``(N, 2)`` points."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(points) == 0:
        return np.zeros((0, 2))
    homogeneous = np.column_stack([points, np.ones(len(points))])
    mapped = homogeneous @ matrix.T
    w = mapped[:, 2:3]
    if np.any(np.abs(w) < 1e-12):
        raise np.linalg.LinAlgError("point maps to infinity")
    return mapped[:, :2] / w


# ---------------------------------------------------------------------------
# Sequence IO
# ---------------------------------------------------------------------------


def read_seqinfo(path: Path) -> dict:
    parser = configparser.ConfigParser()
    parser.read(path)
    seq = parser["Sequence"]
    return {
        "name": seq["name"],
        "fps": float(seq["frameRate"]),
        "frames": int(seq["seqLength"]),
        "width": int(seq["imWidth"]),
        "height": int(seq["imHeight"]),
    }


def read_gt(path: Path) -> dict[int, list[dict]]:
    """Group MOT rows ``(frame, id, x, y, w, h, conf, class, vis)`` by frame."""
    by_frame: dict[int, list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        values = [float(value) for value in line.split(",")]
        frame, track_id, x, y, w, h, conf, class_id, visibility = values
        by_frame.setdefault(int(frame), []).append(
            {
                "frame": int(frame),
                "id": int(track_id),
                "box": (x, y, w, h),
                "class_id": int(class_id),
                "conf": conf,
                "visibility": visibility,
            }
        )
    return by_frame


@dataclass
class CmotSequence:
    seq_id: str
    split: str
    video: Path
    fps: float
    width: int
    height: int
    frames: int
    rows: dict[int, list[dict]]

    @property
    def by_track(self) -> dict[int, list[dict]]:
        tracks: dict[int, list[dict]] = {}
        for frame in sorted(self.rows):
            for row in self.rows[frame]:
                tracks.setdefault(row["id"], []).append(row)
        for rows in tracks.values():
            rows.sort(key=lambda row: row["frame"])
        return tracks


def load_sequence(root: Path, split: str, seq_id: str) -> CmotSequence:
    root = Path(root)
    video = root / "videos" / split / f"{seq_id}.mp4"
    ann = root / "annotations" / f"CMOT-{split}" / seq_id
    if not video.is_file() or not ann.is_dir():
        raise FileNotFoundError(f"missing CMOT sequence {split}/{seq_id}")
    info = read_seqinfo(ann / "seqinfo.ini")
    return CmotSequence(
        seq_id=seq_id,
        split=split,
        video=video,
        fps=info["fps"],
        width=info["width"],
        height=info["height"],
        frames=info["frames"],
        rows=read_gt(ann / "gt.txt"),
    )


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


@dataclass
class CmotCalibration:
    sequence: str
    image_size: tuple[int, int]
    ground_points: np.ndarray
    world_points: np.ndarray
    scale: float = 1.0
    road_polygons: list[np.ndarray] = field(default_factory=list)
    walkable_polygons: list[np.ndarray] = field(default_factory=list)
    robot_route: np.ndarray | None = None
    road_width: float = 8.0
    goal_indices: list[int] = field(default_factory=list)
    footprint_overrides: dict[int, tuple[float, float]] = field(default_factory=dict)
    vehicle_dimensions: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(VEHICLE_DIMENSIONS)
    )
    notes: str = ""

    @classmethod
    def from_annotation(cls, path: Path) -> "CmotCalibration":
        """Build a calibration from the browser annotator's JSON.

        ``calibration.points`` are ordered top-left, top-right, bottom-right,
        bottom-left; they map to ``(0,0), (W,0), (W,H), (0,H)`` in metres.
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        rect = data.get("calibration")
        if rect:
            ground_points = np.asarray(rect["points"], dtype=float)
            width = float(rect["width_m"])
            height = float(rect["height_m"])
            world_points = np.array(
                [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]],
                dtype=float,
            )
            scale = float(data.get("scale", 1.0))
            road_width = float(data.get("road_width", width)) * scale
        else:
            ground_points = np.asarray(data["ground_points"], dtype=float)
            world_points = np.asarray(data["world_points"], dtype=float)
            width = float(world_points[:, 0].max() - world_points[:, 0].min())
            height = float(world_points[:, 1].max() - world_points[:, 1].min())
            scale = float(data.get("scale", 1.0))
            road_width = float(data.get("road_width", width)) * scale

        footprint_overrides: dict[int, tuple[float, float]] = {}
        for vehicle in data.get("vehicles", []):
            footprint = vehicle.get("footprint_m")
            if footprint:
                footprint_overrides[int(vehicle["track_id"])] = (
                    float(footprint[0]),
                    float(footprint[1]),
                )

        return cls(
            sequence=str(data["sequence"]),
            image_size=tuple(data.get("image_size", (0, 0))),
            ground_points=ground_points,
            world_points=world_points,
            scale=scale,
            road_polygons=[
                np.asarray(poly, dtype=float) for poly in data.get("road_polygons", [])
            ],
            walkable_polygons=[
                np.asarray(poly, dtype=float)
                for poly in data.get("walkable_polygons", [])
            ],
            robot_route=(
                np.asarray(data["route"], dtype=float) if data.get("route") else None
            ),
            road_width=road_width,
            goal_indices=[int(index) for index in data.get("goals", [])],
            footprint_overrides=footprint_overrides,
            vehicle_dimensions=dict(VEHICLE_DIMENSIONS),
            notes=f"browser annotation: {path}",
        )

    @classmethod
    def from_path(cls, path: Path) -> "CmotCalibration":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        dims = {
            name: tuple(values)
            for name, values in data.get("vehicle_dimensions", {}).items()
        }
        footprint_overrides = {
            int(key): (float(value[0]), float(value[1]))
            for key, value in data.get("vehicle_footprints", {}).items()
        }
        return cls(
            sequence=data["sequence"],
            image_size=tuple(data.get("image_size", (0, 0))),
            ground_points=np.asarray(data["ground_points"], dtype=float),
            world_points=np.asarray(data["world_points"], dtype=float),
            scale=float(data.get("scale", 1.0)),
            road_polygons=[
                np.asarray(poly, dtype=float) for poly in data.get("road_polygons", [])
            ],
            walkable_polygons=[
                np.asarray(poly, dtype=float)
                for poly in data.get("walkable_polygons", [])
            ],
            robot_route=(
                np.asarray(data["robot_route"], dtype=float)
                if data.get("robot_route")
                else None
            ),
            road_width=float(data.get("road_width", 8.0)),
            goal_indices=[int(index) for index in data.get("goals", [])],
            footprint_overrides=footprint_overrides,
            vehicle_dimensions=dims or dict(VEHICLE_DIMENSIONS),
            notes=data.get("notes", ""),
        )

    def to_json(self) -> dict:
        return {
            "sequence": self.sequence,
            "image_size": list(self.image_size),
            "ground_points": self.ground_points.tolist(),
            "world_points": self.world_points.tolist(),
            "scale": self.scale,
            "road_polygons": [poly.tolist() for poly in self.road_polygons],
            "walkable_polygons": [poly.tolist() for poly in self.walkable_polygons],
            "robot_route": None if self.robot_route is None else self.robot_route.tolist(),
            "road_width": self.road_width,
            "goals": self.goal_indices,
            "vehicle_footprints": {
                str(track_id): list(dims)
                for track_id, dims in self.footprint_overrides.items()
            },
            "vehicle_dimensions": {
                name: list(dims) for name, dims in self.vehicle_dimensions.items()
            },
            "notes": self.notes,
        }

    def matrix(self) -> np.ndarray:
        return homography(self.ground_points, self.world_points)

    def to_bev_raw(self, points: np.ndarray) -> np.ndarray:
        return project(self.matrix(), points) * self.scale

    def from_bev_raw(self, points: np.ndarray) -> np.ndarray:
        return project(np.linalg.inv(self.matrix()), np.asarray(points) / self.scale)


def fit_scale(
    sequence: CmotSequence,
    calibration: CmotCalibration,
) -> tuple[CmotCalibration, dict]:
    """Scale the BEV frame so vehicle footprints match their class widths.

    A vehicle's image bottom edge spans its visible ground width. The lower
    percentile over a track approximates the true width (side-on / front-on
    views), so the 20th percentile is used as the scale bar.
    """
    matrix = calibration.matrix()
    ratios: list[float] = []
    samples: list[dict] = []
    for track_id, rows in sequence.by_track.items():
        kind = class_kind(rows[0]["class_id"])
        if kind != "vehicle":
            continue
        name = class_name(rows[0]["class_id"])
        length, _width = calibration.vehicle_dimensions.get(
            name, VEHICLE_DIMENSIONS.get(name, (9.0, 2.5))
        )
        step = max(1, len(rows) // 40)
        for row in rows[::step]:
            x, y, w, h = row["box"]
            corners = project(
                matrix,
                [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
            )
            width_bev = float(np.linalg.norm(corners[1] - corners[0]))
            height_bev = float(np.linalg.norm(corners[3] - corners[0]))
            # The longer *image* bbox side is the one that contains most of the
            # vehicle length; the other side is dominated by its height.
            estimate = width_bev if w >= h else height_bev
            if estimate < 1e-6:
                continue
            ratios.append(length / estimate)
            samples.append(
                {
                    "id": track_id,
                    "class": name,
                    "width_bev": width_bev,
                    "height_bev": height_bev,
                    "estimate": estimate,
                }
            )
    if not ratios:
        return calibration, {"factor": 1.0, "samples": 0}
    factor = float(np.median(ratios))
    stats = {
        "factor": factor,
        "samples": len(ratios),
        "ratio_median": factor,
        "ratio_p25": float(np.percentile(ratios, 25)),
        "ratio_p75": float(np.percentile(ratios, 75)),
    }
    return replace(calibration, scale=calibration.scale * factor), stats


def validate_vehicle_quads(
    calibration: CmotCalibration, annotation_path: Path
) -> list[dict]:
    """Project annotated vehicle ground quads and compare to class priors.

    The annotator records corners as front-left, front-right, rear-right,
    rear-left, so edge 0-1 is the width and edge 1-2 the length.
    """
    data = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
    matrix = calibration.matrix()
    rows: list[dict] = []
    for vehicle in data.get("vehicles", []):
        corners = np.asarray(vehicle["corners"], dtype=float)
        if corners.shape != (4, 2):
            continue
        world = project(matrix, corners) * calibration.scale
        edges = [
            float(np.linalg.norm(world[(i + 1) % 4] - world[i]))
            for i in range(4)
        ]
        name = str(vehicle.get("class", ""))
        if name.isdigit():
            name = class_name(int(name))
        prior = calibration.footprint_overrides.get(
            int(vehicle.get("track_id", -1)),
            calibration.vehicle_dimensions.get(name, (None, None)),
        )
        rows.append(
            {
                "track_id": vehicle.get("track_id"),
                "class": name,
                "width_m": edges[0],
                "length_m": edges[1],
                "prior_length": prior[0],
                "prior_width": prior[1],
            }
        )
    return rows


def apply_vehicle_quads(replay: "CmotReplay", annotation_path: Path) -> list[int]:
    """Shift annotated vehicle tracks to their ground-quad center.

    The MOT boxes are axis-aligned and include vehicle height, so their center
    is offset from the true ground center. The annotated quad fixes that offset
    at the reference frame. The rectangle orientation is deliberately left as
    the smoothed track tangent; it is not rotated to the quad, which would make
    the box point off the path. Returns the corrected track ids.
    """
    data = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
    frame = int(round(float(data.get("frame_time_s", 0.0)) / replay.dt))
    frame = int(np.clip(frame, 0, len(replay) - 1))
    matrix = replay.calibration.matrix()
    corrected: list[int] = []

    for vehicle in data.get("vehicles", []):
        corners = np.asarray(vehicle["corners"], dtype=float)
        if corners.shape != (4, 2):
            continue
        matches = np.where(replay.track_ids == int(vehicle["track_id"]))[0]
        if not len(matches):
            continue
        index = int(matches[0])
        if not replay.active[frame, index]:
            continue
        world = (
            project(matrix, corners) * replay.calibration.scale
        ) @ replay.orientation - replay.origin
        center = world.mean(axis=0)
        replay.positions[:, index] += center - replay.positions[frame, index]
        corrected.append(int(vehicle["track_id"]))
    return corrected


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < 3:
        return values
    window = min(window, len(values))
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")


def _unit(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-9:
        return fallback.copy()
    return vector / norm


def _smooth_heading_sequence(
    headings: np.ndarray,
    speeds: np.ndarray,
    fallback: np.ndarray,
    alpha: float = 0.20,
    window: int = 15,
) -> np.ndarray:
    """Low-pass a heading sequence without 180-degree flips.

    The raw velocity direction is noise-dominated when a rig is parked or
    creeping. Instead of switching to the route heading (which can differ by
    90 degrees and makes the rectangle snap), freeze the heading below the speed
    threshold, align each new vector with the previous one, and average.
    """
    current = np.asarray(fallback, dtype=float)
    current = current / max(float(np.linalg.norm(current)), 1e-9)
    filtered = np.zeros_like(headings)
    for i in range(len(headings)):
        if speeds[i] > 0.20 and np.all(np.isfinite(headings[i])):
            candidate = headings[i] / max(float(speeds[i]), 1e-9)
            if float(np.dot(candidate, current)) < 0.0:
                candidate = -candidate
            current = (1.0 - alpha) * current + alpha * candidate
            current = current / max(float(np.linalg.norm(current)), 1e-9)
        filtered[i] = current

    if window > 1 and len(filtered) > 2:
        window = min(window, len(filtered))
        left = (window - 1) // 2
        right = window - 1 - left
        padded = np.pad(filtered, ((left, right), (0, 0)), mode="edge")
        kernel = np.ones(window) / window
        smoothed = np.column_stack(
            [
                np.convolve(padded[:, 0], kernel, mode="valid"),
                np.convolve(padded[:, 1], kernel, mode="valid"),
            ]
        )
        norms = np.linalg.norm(smoothed, axis=1, keepdims=True)
        filtered = np.where(norms > 1e-9, smoothed / np.maximum(norms, 1e-9), filtered)
    return filtered


def _image_orientation(calibration: "CmotCalibration") -> np.ndarray:
    """Return a 2x2 map with image-right on +x and image-up on +y.

    A homography fitted from arbitrary point order can be left-handed, which
    mirrors the BEV scene across a diagonal. This similarity/reflection fixes
    the display orientation while preserving distances.
    """
    matrix = calibration.matrix()
    center = calibration.ground_points.mean(axis=0)
    p0 = project(matrix, center.reshape(1, 2))[0] * calibration.scale
    right = (
        project(matrix, (center + np.array([1.0, 0.0])).reshape(1, 2))[0]
        * calibration.scale
        - p0
    )
    down = (
        project(matrix, (center + np.array([0.0, 1.0])).reshape(1, 2))[0]
        * calibration.scale
        - p0
    )
    norm_right = float(np.linalg.norm(right))
    norm_down = float(np.linalg.norm(down))
    if norm_right < 1e-9 or norm_down < 1e-9:
        return np.eye(2)
    ex = right / norm_right
    ey = -down / norm_down
    ey = ey - float(np.dot(ey, ex)) * ex
    norm_ey = float(np.linalg.norm(ey))
    if norm_ey < 1e-9:
        return np.eye(2)
    return np.column_stack([ex, ey / norm_ey])


def _route_heading(route: np.ndarray | None, point: np.ndarray) -> np.ndarray:
    """Unit tangent of the nearest route segment (for parked vehicles)."""
    if route is None or len(route) < 2:
        return np.array([1.0, 0.0])
    best: np.ndarray | None = None
    best_distance = np.inf
    for start, end in zip(route[:-1], route[1:]):
        direction = end - start
        length_sq = float(np.dot(direction, direction))
        if length_sq < 1e-12:
            continue
        t = float(np.clip(np.dot(point - start, direction) / length_sq, 0.0, 1.0))
        distance = float(np.linalg.norm(point - (start + t * direction)))
        if distance < best_distance:
            best_distance = distance
            best = direction / math.sqrt(length_sq)
    return best if best is not None else np.array([1.0, 0.0])


@dataclass
class CmotReplay:
    sequence: str
    split: str
    fps: float
    dt: float
    arena_size: float
    origin: np.ndarray
    orientation: np.ndarray
    calibration: CmotCalibration
    times: np.ndarray
    track_ids: np.ndarray
    kinds: list[str]
    classes: np.ndarray
    footprints: list[tuple[float, float] | None]
    positions: np.ndarray          # (T, N, 2)
    headings: np.ndarray           # (T, N, 2)
    speeds: np.ndarray             # (T, N)
    states: np.ndarray             # (T, N) object
    active: np.ndarray             # (T, N)
    road_polygons: list[np.ndarray]
    walkable_polygons: list[np.ndarray]
    robot_route: np.ndarray
    road_width: float
    goal_indices: list[int]

    def __len__(self) -> int:
        return len(self.times)

    def from_bev(self, points: np.ndarray) -> np.ndarray:
        shifted = np.asarray(points) + self.origin
        unrotated = shifted @ self.orientation.T
        return self.calibration.from_bev_raw(unrotated)

    def _agent(
        self,
        index: int,
        pos: np.ndarray,
        heading: np.ndarray,
        speed: float,
        state: str,
    ) -> Agent:
        kind = self.kinds[index]
        footprint = self.footprints[index]
        if kind == "vehicle" and footprint is not None:
            _length, width = footprint
            d_s = max(0.5 * width, 0.6)
            # The safety radius is a robot-clearance radius, not half the
            # trailer length; a long flatbed would otherwise create a 9 m
            # exclusion zone around its centre.
            d_c = max(0.5 * width + 1.5, 3.0)
        else:
            d_s, d_c = HUMAN_D_S, HUMAN_D_C
        return Agent(
            kind=kind,
            pos=np.asarray(pos, dtype=float).copy(),
            heading=np.asarray(heading, dtype=float).copy(),
            state=str(state),
            D_S=d_s,
            D_C=d_c,
            speed=float(speed),
            nominal_speed=max(float(speed), 0.5),
            footprint=footprint,
            source_id=int(self.track_ids[index]),
            class_id=int(self.classes[index]),
        )

    def agents_at(self, frame: int) -> list[Agent]:
        frame = int(np.clip(frame, 0, len(self) - 1))
        return [
            self._agent(
                index,
                self.positions[frame, index],
                self.headings[frame, index],
                float(self.speeds[frame, index]),
                str(self.states[frame, index]),
            )
            for index in range(len(self.track_ids))
            if self.active[frame, index]
        ]

    def final_state(self) -> dict:
        """Last observed pose for every track that ever appeared."""
        n = len(self.track_ids)
        positions = np.zeros((n, 2))
        headings = np.tile(np.array([1.0, 0.0]), (n, 1))
        speeds = np.zeros(n)
        states = np.full(n, "moving", dtype=object)
        active = np.zeros(n, dtype=bool)
        for index in range(n):
            frames = np.where(self.active[:, index])[0]
            if not len(frames):
                continue
            last = int(frames[-1])
            positions[index] = self.positions[last, index]
            headings[index] = self.headings[last, index]
            speeds[index] = self.speeds[last, index]
            states[index] = self.states[last, index]
            active[index] = True
        return {
            "positions": positions,
            "headings": headings,
            "speeds": speeds,
            "states": states,
            "active": active,
        }

    def final_agents(self) -> list[Agent]:
        """Freeze every track at its last observed pose."""
        state = self.final_state()
        return [
            self._agent(
                index,
                state["positions"][index],
                state["headings"][index],
                float(state["speeds"][index]),
                str(state["states"][index]),
            )
            for index in range(len(self.track_ids))
            if state["active"][index]
        ]

    def road_areas(self) -> list[RoadArea]:
        areas = [
            RoadArea(poly, kind="road", label="road") for poly in self.road_polygons
        ]
        areas += [
            RoadArea(poly, kind="walkable", label="walkable")
            for poly in self.walkable_polygons
        ]
        return areas

    def to_scene(self, frame: int = 0) -> Scene:
        route = self.robot_route
        nodes = [Node(kind=None, role="junction", pos=point.copy()) for point in route]
        highways = [
            Highway(u=i, v=i + 1, access=C.SHARED, width=self.road_width)
            for i in range(len(nodes) - 1)
        ]
        heading = _unit(route[1] - route[0], np.array([1.0, 0.0]))
        goals = sorted(
            {index for index in self.goal_indices if 0 <= index < len(nodes)}
        )
        if not goals:
            goals = [len(nodes) - 1]
        first_goal = goals[0]
        initial_route = list(range(first_goal + 1))
        itinerary = list(range(len(nodes)))
        layout = replace(
            C.Layout.for_arena(self.arena_size),
            robot_speed=1.2,
            lookahead=2.5,
            arrival_radius=1.5,
        )
        scene = Scene(
            arena_size=self.arena_size,
            nodes=nodes,
            highways=highways,
            agents=self.agents_at(frame),
            road_areas=self.road_areas(),
            robot_pos=route[0].copy(),
            robot_heading=heading,
            robot_route=initial_route,
            goal_node=first_goal,
            robot_goals=goals,
            robot_itinerary=itinerary,
            seed=0,
            layout=layout,
        )
        scene.road_map = RoadMap.from_scene(scene)
        return scene


def build_replay(
    sequence: CmotSequence,
    calibration: CmotCalibration,
    dt: float = 0.2,
    max_gap_s: float = 2.0,
    smooth_s: float = 0.2,
    heading_smooth_s: float = 0.8,
    heading_alpha: float = 0.2,
    margin: float = 6.0,
) -> CmotReplay:
    """Project annotations to BEV, interpolate, smooth, and resample."""
    matrix = calibration.matrix()
    orientation = _image_orientation(calibration)
    route_raw = (
        calibration.to_bev_raw(calibration.robot_route) @ orientation
        if calibration.robot_route is not None
        else None
    )
    tracks = sequence.by_track
    track_ids = sorted(
        track_id
        for track_id, rows in tracks.items()
        if class_kind(rows[0]["class_id"]) != "static"
    )
    if not track_ids:
        raise ValueError(f"{sequence.seq_id} has no movable tracks")

    target_times = np.arange(
        0.0, sequence.frames / sequence.fps + 1e-9, dt
    )
    n_frames = len(target_times)
    n_tracks = len(track_ids)

    kinds: list[str] = []
    classes: list[int] = []
    footprints: list[tuple[float, float] | None] = []
    positions = np.full((n_frames, n_tracks, 2), np.nan)
    headings = np.tile(np.array([1.0, 0.0]), (n_frames, n_tracks, 1))
    speeds = np.zeros((n_frames, n_tracks))
    states = np.full((n_frames, n_tracks), "moving", dtype=object)
    active = np.zeros((n_frames, n_tracks), dtype=bool)

    max_gap_frames = max(1.0, max_gap_s * sequence.fps)

    for index, track_id in enumerate(track_ids):
        rows = tracks[track_id]
        class_id = int(rows[0]["class_id"])
        kind = class_kind(class_id)
        kinds.append(kind)
        classes.append(class_id)
        if kind == "vehicle":
            override = calibration.footprint_overrides.get(track_id)
            if override is not None:
                footprints.append(override)
            else:
                name = class_name(class_id)
                footprints.append(
                    calibration.vehicle_dimensions.get(
                        name, VEHICLE_DIMENSIONS.get(name, (9.0, 2.5))
                    )
                )
        else:
            footprints.append(None)

        frames = np.array([row["frame"] for row in rows], dtype=float)
        boxes = np.array([row["box"] for row in rows], dtype=float)
        if kind == "vehicle":
            # The bbox centre is a better anchor for a large oriented footprint;
            # the bottom-centre is the near ground edge and would leave half the
            # rectangle outside the vehicle.
            anchor = np.column_stack(
                [boxes[:, 0] + boxes[:, 2] / 2.0, boxes[:, 1] + boxes[:, 3] / 2.0]
            )
        else:
            anchor = np.column_stack(
                [boxes[:, 0] + boxes[:, 2] / 2.0, boxes[:, 1] + boxes[:, 3]]
            )
        world = (project(matrix, anchor) * calibration.scale) @ orientation

        f0, f1 = int(frames.min()), int(frames.max())
        grid = np.arange(f0, f1 + 1)
        # Vehicles are smoother than people; a longer window kills box jitter
        # without visibly rounding their turns.
        kind_smooth_s = 0.5 if kind == "vehicle" else smooth_s
        smooth_frames = max(1, int(round(kind_smooth_s * sequence.fps)))
        x = _moving_average(np.interp(grid, frames, world[:, 0]), smooth_frames)
        y = _moving_average(np.interp(grid, frames, world[:, 1]), smooth_frames)

        vx = np.gradient(x, 1.0 / sequence.fps)
        vy = np.gradient(y, 1.0 / sequence.fps)
        speed_grid = np.hypot(vx, vy)
        heading_grid = np.column_stack([vx, vy])
        reliable = np.where(speed_grid > 0.20)[0]
        if len(reliable):
            fallback = heading_grid[reliable[0]] / max(
                float(speed_grid[reliable[0]]), 1e-9
            )
        else:
            fallback = _route_heading(route_raw, world[0])
        heading_grid = _smooth_heading_sequence(
            heading_grid,
            speed_grid,
            fallback,
            alpha=heading_alpha,
            window=max(1, int(round(heading_smooth_s * sequence.fps))),
        )

        # A frame is active only when an annotation is close enough; this stops
        # long occlusion gaps from being filled with straight-line guesses.
        gap = np.min(np.abs(grid[:, None] - frames[None, :]), axis=1)
        gap_ok = gap <= max_gap_frames

        for t_index, time_s in enumerate(target_times):
            source_frame = int(round(time_s * sequence.fps)) + 1
            if source_frame < f0 or source_frame > f1:
                continue
            local = source_frame - f0
            if not gap_ok[local]:
                continue
            active[t_index, index] = True
            positions[t_index, index] = (x[local], y[local])
            speed = float(speed_grid[local])
            speeds[t_index, index] = speed
            heading = heading_grid[local]
            if not np.all(np.isfinite(heading)) or np.linalg.norm(heading) < 1e-9:
                heading = fallback
            headings[t_index, index] = heading / np.linalg.norm(heading)
            states[t_index, index] = "working" if speed < 0.15 else "moving"

    # -- fit the scene bounds -------------------------------------------------
    raw_polygons = [
        calibration.to_bev_raw(poly) @ orientation
        for poly in calibration.road_polygons
    ]
    raw_walkable = [
        calibration.to_bev_raw(poly) @ orientation
        for poly in calibration.walkable_polygons
    ]
    raw_route = route_raw if route_raw is not None else np.zeros((0, 2))
    points = [poly.reshape(-1, 2) for poly in raw_polygons + raw_walkable]
    points.append(raw_route.reshape(-1, 2))
    points.append(positions[np.isfinite(positions).all(axis=2)])
    stacked = np.vstack([p for p in points if len(p)])
    lower = stacked.min(axis=0) - margin
    upper = stacked.max(axis=0) + margin
    origin = lower
    arena = float(max(upper - lower)) + 0.01

    road_polygons = [poly - origin for poly in raw_polygons]
    walkable_polygons = [poly - origin for poly in raw_walkable]
    robot_route = raw_route - origin
    positions = positions - origin

    return CmotReplay(
        sequence=sequence.seq_id,
        split=sequence.split,
        fps=sequence.fps,
        dt=dt,
        arena_size=arena,
        origin=origin,
        orientation=orientation,
        calibration=calibration,
        times=target_times,
        track_ids=np.asarray(track_ids),
        kinds=kinds,
        classes=np.asarray(classes),
        footprints=footprints,
        positions=positions,
        headings=headings,
        speeds=speeds,
        states=states,
        active=active,
        road_polygons=road_polygons,
        walkable_polygons=walkable_polygons,
        robot_route=robot_route,
        road_width=calibration.road_width,
        goal_indices=list(calibration.goal_indices),
    )


# ---------------------------------------------------------------------------
# Replay environment (robot in the loop, recorded agents pinned)
# ---------------------------------------------------------------------------


@dataclass
class ReplayEnv:
    """A ``ConstructionEnv``-compatible loop over a recorded CMOT replay.

    Recorded agents are pinned to their measured poses each step; only the robot
    integrates. Agents therefore do not react to the robot, so this measures the
    robot's avoidance against real-world motion, not reciprocal interaction.
    """

    replay: CmotReplay
    frame: int = 0
    dt: float = field(init=False)
    scene: Scene = field(init=False)
    robot: Robot = field(init=False)
    layout: C.Layout = field(init=False)
    t: float = 0.0
    travel_time: float = 0.0
    freeze_time: float = 0.0
    intrusion_integral: float = 0.0
    offroad_integral: float = 0.0
    offroad_time: float = 0.0
    safety_time: float = 0.0
    blindspot_time: float = 0.0
    seen_time: float = 0.0
    n_collision_steps: int = 0
    n_collision_events: int = 0
    min_h_S_run: float = math.inf
    min_h_C_run: float = math.inf
    robot_trajectory: list[np.ndarray] = field(init=False, default_factory=list)
    _contact: dict[int, bool] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.dt = self.replay.dt
        self.scene = self.replay.to_scene(0)
        self.layout = self.scene.resolved_layout
        self.robot = Robot(
            pos=self.scene.robot_pos.copy(),
            heading=self.scene.robot_heading.copy(),
            goal=self.scene.goal_pos.copy(),
            route=list(self.scene.robot_route),
            goal_node=self.scene.goal_node,
            goals=list(self.scene.robot_goals),
            D_S=self.layout.robot_radii["D_S"],
            D_C=self.layout.robot_radii["D_C"],
        )
        self._reset_logs()

    def _reset_logs(self) -> None:
        self.frame = 0
        self.t = 0.0
        self.travel_time = 0.0
        self.freeze_time = 0.0
        self.intrusion_integral = 0.0
        self.offroad_integral = 0.0
        self.offroad_time = 0.0
        self.safety_time = 0.0
        self.blindspot_time = 0.0
        self.seen_time = 0.0
        self.n_collision_steps = 0
        self.n_collision_events = 0
        self.min_h_S_run = math.inf
        self.min_h_C_run = math.inf
        self._contact = {}
        self.robot.history = [self.robot.pos.copy()]
        self.robot_trajectory = [self.robot.pos.copy()]
        self.scene.agents = self.replay.agents_at(0)

    def reset(self) -> Observation:
        self._reset_logs()
        return self.observe()

    def _robot_reached_goal(self) -> bool:
        return float(np.linalg.norm(self.robot.pos - self.robot.goal)) < self.layout.arrival_radius

    def advance_robot_goal(self) -> bool:
        self.robot.goals_reached += 1
        self.robot.goal_index += 1
        if self.robot.goal_index >= len(self.robot.goals):
            return False
        target = self.robot.goals[self.robot.goal_index]
        previous = self.robot.goal_node
        self.robot.route = list(range(previous, target + 1))
        self.robot.goal_node = target
        self.robot.goal = self.scene.nodes[target].pos.copy()
        return True

    def observe(self) -> Observation:
        hist_len = C.HISTORY_STEPS
        agents = self.scene.agents
        m = len(agents)
        histories = np.zeros((m, hist_len, 2))
        for i, agent in enumerate(agents):
            track_index = int(np.where(self.replay.track_ids == agent.source_id)[0][0])
            start = max(0, self.frame - hist_len + 1)
            window = self.replay.positions[start : self.frame + 1, track_index]
            window = window[np.isfinite(window).all(axis=1)]
            if len(window) == 0:
                window = np.array([agent.pos])
            pad = hist_len - len(window)
            histories[i, :pad] = window[0]
            histories[i, pad:] = window[-hist_len:]

        rh = self.robot.history[-hist_len:]
        pad = hist_len - len(rh)
        robot_history = np.zeros((hist_len, 2))
        robot_history[:pad] = rh[0]
        robot_history[pad:] = np.array(rh)

        return Observation(
            t=self.t,
            agent_pos=np.array([a.pos for a in agents]) if agents else np.zeros((0, 2)),
            agent_theta=np.array([a.theta for a in agents]) if agents else np.zeros(0),
            agent_kind=[a.kind for a in agents],
            agent_state=[a.state for a in agents],
            histories=histories,
            robot_pos=self.robot.pos.copy(),
            robot_theta=self.robot.theta,
            robot_history=robot_history,
            arena=self.scene.arena_size,
            road_map=self.scene.road_map,
        )

    @staticmethod
    def _h_S(robot_pos, agent_pos, radius: float) -> float:
        return float(np.sum((robot_pos - agent_pos) ** 2) - radius**2)

    def step(self, robot_cmd: tuple[float, float] | None = None) -> StepInfo:
        if robot_cmd is None:
            robot_cmd = (0.0, 0.0)
        v, omega = robot_cmd
        v = float(np.clip(v, 0.0, self.layout.robot_speed))
        omega = float(np.clip(omega, -C.ROBOT_MAX_OMEGA, C.ROBOT_MAX_OMEGA))

        # Pin the agents to the next recorded frame, then integrate the robot.
        # Once the clip is exhausted, keep every track at its last observed pose
        # so the robot can finish its route.
        if self.frame < len(self.replay) - 1:
            self.frame += 1
            self.scene.agents = self.replay.agents_at(self.frame)
        else:
            self.scene.agents = self.replay.final_agents()

        self.robot.pos, theta = unicycle_step(
            self.robot.pos, self.robot.theta, v, omega, self.dt
        )
        self.robot.heading = np.array([np.cos(theta), np.sin(theta)])
        self.robot.speed = v
        self.robot.omega = omega
        self.robot.history.append(self.robot.pos.copy())
        self.robot_trajectory.append(self.robot.pos.copy())
        return self.log_step(v)

    def log_step(self, robot_speed: float) -> StepInfo:
        agents = self.scene.agents
        h_s = np.array(
            [self._h_S(self.robot.pos, a.pos, a.D_S) for a in agents], dtype=float
        )
        h_c = np.array(
            [self._h_S(self.robot.pos, a.pos, a.D_C) for a in agents], dtype=float
        )
        violating = h_s < 0.0
        for agent, is_violating in zip(agents, violating):
            previous = self._contact.get(agent.source_id, False)
            if is_violating and not previous:
                self.n_collision_events += 1
            self._contact[agent.source_id] = bool(is_violating)
        self.n_collision_steps += int(bool(violating.any()))
        self.intrusion_integral += float(np.sum(np.maximum(0.0, -h_c)) * self.dt)

        moving = robot_speed > C.ROBOT_MOVE_EPS
        blind_agents = 0
        seen_agents = 0
        safety = 0.0
        for a in agents:
            delta = self.robot.pos - a.pos
            r = float(np.linalg.norm(delta))
            theta = float(np.arctan2(delta[1], delta[0])) - a.theta
            safety += float(safety_deficit(r, a.D_C))
            if moving and r < C.BLIND_INTERACT_FRAC * a.D_C:
                profile = a.profile or default_profile(
                    a.kind, self.layout, a.carrying
                )
                state = visibility_state(profile, r, theta)
                if state == BLIND:
                    blind_agents += 1
                elif state == SEEN:
                    seen_agents += 1
        self.safety_time += self.dt * safety
        self.blindspot_time += self.dt * blind_agents
        self.seen_time += self.dt * seen_agents
        step_min_s = float(h_s.min()) if h_s.size else math.inf
        step_min_c = float(h_c.min()) if h_c.size else math.inf
        self.min_h_S_run = min(self.min_h_S_run, step_min_s)
        self.min_h_C_run = min(self.min_h_C_run, step_min_c)

        road_map = getattr(self.scene, "road_map", None)
        margin = C.ROAD_MARGIN_FRAC * self.scene.arena_size
        if road_map is not None and road_map.has_geometry:
            on_road = float(road_map.road_margin(self.robot.pos[None, :])[0])
        else:
            on_road = math.inf
        excess = max(0.0, margin - on_road)
        self.offroad_integral += excess * self.dt
        self.offroad_time += self.dt * float(on_road < 0.0)

        reached = self._robot_reached_goal()
        froze = (not reached) and robot_speed < 1e-3
        self.freeze_time += self.dt * float(froze)
        self.travel_time += self.dt * float(not reached)
        self.t += self.dt
        return StepInfo(
            t=self.t,
            robot_reached_goal=reached,
            min_h_S=step_min_s,
            min_h_C=step_min_c,
            collision=bool(violating.any()),
            froze=froze,
            offroad_integral=self.offroad_integral,
            offroad_time=self.offroad_time,
            safety_time=self.safety_time,
            blindspot_time=self.blindspot_time,
            seen_time=self.seen_time,
        )

    @property
    def J(self) -> float:
        return (
            self.travel_time
            + C.LAMBDA_SAFETY * self.safety_time
            + C.LAMBDA_FREEZE * self.freeze_time
            + C.LAMBDA_OFFROAD * self.offroad_time
            + C.LAMBDA_BLIND
            * (self.blindspot_time - C.BETA_SEEN * self.seen_time)
        )

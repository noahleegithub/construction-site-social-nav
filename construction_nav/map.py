"""Road / off-road geometry for generated sites and real-world replays.

The generated worksite's walkable area is the union of corridor rectangles (one
per :class:`~construction_nav.entities.Highway`). CMOT replay scenes instead
provide explicit road/walkable polygons. The optional ``disks`` field is kept for
callers that want rounded node areas but is not populated by either builder, so
the map matches the renderer's corridor geometry.

Everything here is pure NumPy so the core environment keeps working without the
optional ML extras. ``road_margin`` is positive inside the road and non-positive
off it; the environment and planner turn that into the off-road cost term.

The map is *not* the same thing as the figure's hazard hatch: the hatch is a
rendering of the arena complement, while this module is the geometry the methods
can query.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from ``points`` ``(..., 2)`` to segment ``a--b``."""
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return np.linalg.norm(points - a, axis=-1)
    t = np.clip(((points - a) @ ab) / denom, 0.0, 1.0)
    projection = a + t[..., None] * ab
    return np.linalg.norm(points - projection, axis=-1)


def _points_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Ray-casting point-in-polygon test for ``(..., 2)`` points."""
    x = points[..., 0]
    y = points[..., 1]
    inside = np.zeros(x.shape, dtype=bool)
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        crosses = (yi > y) != (yj > y)
        denominator = yj - yi
        if abs(denominator) > 1e-12:
            x_cross = (xj - xi) * (y - yi) / denominator + xi
            inside ^= crosses & (x < x_cross)
        j = i
    return inside


def _polygon_signed_distance(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Positive inside ``polygon``, negative outside; distance to the boundary."""
    distance = np.full(points.shape[:-1], np.inf)
    n = len(polygon)
    for i in range(n):
        distance = np.minimum(
            distance,
            _segment_distance(points, polygon[i], polygon[(i + 1) % n]),
        )
    return np.where(_points_in_polygon(points, polygon), distance, -distance)


@dataclass
class RoadMap:
    """Union of corridor segments, node disks, and road/walkable polygons."""

    arena: float
    #: ``(x0, y0, x1, y1, width)`` corridor centre-lines.
    corridors: tuple[tuple[float, float, float, float, float], ...] = ()
    #: ``(x, y, radius)`` disks at graph nodes.
    disks: tuple[tuple[float, float, float], ...] = ()
    #: Closed road/walkable polygons (CMOT replays).
    polygons: tuple[np.ndarray, ...] = ()

    @property
    def has_geometry(self) -> bool:
        return bool(self.corridors or self.disks or self.polygons)

    @classmethod
    def from_scene(cls, scene) -> "RoadMap":
        """Build the map for a generated or replay scene."""
        corridors = []
        for highway in scene.highways:
            p0 = np.asarray(scene.nodes[highway.u].pos, dtype=float)
            p1 = np.asarray(scene.nodes[highway.v].pos, dtype=float)
            corridors.append(
                (float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]),
                 float(highway.width))
            )
        polygons = tuple(
            np.asarray(area.polygon, dtype=float) for area in scene.road_areas
        )
        return cls(
            arena=float(scene.arena_size),
            corridors=tuple(corridors),
            polygons=polygons,
        )

    def road_margin(self, points: np.ndarray) -> np.ndarray:
        """Signed distance inside the road union; positive on-road."""
        points = np.asarray(points, dtype=float)
        shape = points.shape[:-1]
        margin = np.full(shape, -np.inf, dtype=float)
        flats = points.reshape(-1, 2)
        flat_margin = np.full(flats.shape[0], -np.inf, dtype=float)

        for x0, y0, x1, y1, width in self.corridors:
            distance = _segment_distance(
                flats, np.array([x0, y0]), np.array([x1, y1])
            )
            flat_margin = np.maximum(flat_margin, width / 2.0 - distance)
        for x, y, radius in self.disks:
            distance = np.linalg.norm(flats - np.array([x, y]), axis=-1)
            flat_margin = np.maximum(flat_margin, radius - distance)
        for polygon in self.polygons:
            flat_margin = np.maximum(
                flat_margin, _polygon_signed_distance(flats, polygon)
            )

        if not self.has_geometry:
            flat_margin[:] = np.inf
        return flat_margin.reshape(shape)

    def patch(
        self,
        pos: np.ndarray,
        heading: np.ndarray,
        context: float,
        size: int,
    ) -> np.ndarray:
        """Ego-centric, heading-aligned local map patch ``(size, size)``.

        Values are ``road_margin / context`` clipped to ``[-1, 1]``: positive
        on-road, negative off-road, zero at the road edge.
        """
        if context <= 0.0 or size <= 0:
            return np.zeros((size, size), dtype=np.float32)
        forward = np.asarray(heading, dtype=float)
        norm = float(np.linalg.norm(forward))
        if norm < 1e-9:
            forward = np.array([1.0, 0.0])
        else:
            forward = forward / norm
        left = np.array([-forward[1], forward[0]])

        axis = np.linspace(-context, context, size)
        uu, vv = np.meshgrid(axis, axis, indexing="ij")
        world = (
            np.asarray(pos, dtype=float)[None, None, :]
            + uu[..., None] * forward
            + vv[..., None] * left
        )
        margin = self.road_margin(world.reshape(-1, 2)).reshape(size, size)
        return np.clip(margin / context, -1.0, 1.0).astype(np.float32)

    def raster(self, size: int = 96) -> np.ndarray:
        """Global ``(size, size)`` road margin over ``[0, arena]^2``."""
        axis = (np.arange(size) + 0.5) * self.arena / size
        xx, yy = np.meshgrid(axis, axis, indexing="xy")
        return self.road_margin(np.stack([xx, yy], axis=-1))

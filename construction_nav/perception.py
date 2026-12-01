"""Directional 2-D BEV visibility and blindspot model.

The environment used to treat vision as two hard cones: a forward field of view
and a rear blindspot.  This module replaces that with a continuous, per-agent
profile:

``V(r, theta) = attentiveness * A(theta) * H(r - r_blind(theta)) * T(r)``

where ``r_blind(theta)`` blends between an open-sector cutoff and a larger
occluded-sector cutoff, ``A`` is the angular visibility (1 in the forward cone,
``a_blind`` behind), and ``T`` is the near-field handoff trough.  Profiles are
drawn per agent at spawn: carrying a load widens the blind sector and lowers
attentiveness; vehicles have a larger blind sector than humans.

The empirical radial distribution function ``g(r, theta)`` is also provided.
Two versions are computed:

* ``g_agent``  -- area-normalised occupancy, which tends to 1 in the far field;
* ``g_sensor`` -- ``V * g_agent / r``, the 1/r envelope of a fixed-angular
  resolution BEV sensor.

The predictors and planner consume the analytic ``V``/``r_blind`` features, not
``g_sensor``: the 1/r factor is pure geometry and carries no visibility
information.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from construction_nav import config as C


#: Number of scalar visibility features used by the learned predictors.
VIS_FEATURES = 10


def _wrap(theta: float) -> float:
    return float(np.arctan2(np.sin(theta), np.cos(theta)))


def _wrap_arr(theta: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(theta), np.cos(theta))


def _smoothstep(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def _smoothstep_arr(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _angular_weight(theta_rel, profile: "PerceptionProfile"):
    """0 in the forward FOV, 1 in the rear blind sector, smooth between."""
    angle = abs(_wrap(theta_rel)) if np.isscalar(theta_rel) else np.abs(_wrap_arr(theta_rel))
    if np.isscalar(angle):
        if angle <= profile.fov_half_angle:
            return 0.0
        edge = math.pi - profile.blind_half_angle
        if angle >= edge:
            return 1.0
        span = max(edge - profile.fov_half_angle, 1e-6)
        return _smoothstep((angle - profile.fov_half_angle) / span)
    edge = math.pi - profile.blind_half_angle
    span = max(edge - profile.fov_half_angle, 1e-6)
    return _smoothstep_arr((angle - profile.fov_half_angle) / span)


@dataclass(frozen=True)
class BlindSector:
    """A range-limited angular occluder (bonnet, carried load, ...).

    ``S(r, θ)`` is a smooth window in radius and bearing; the visibility field
    multiplies ``(1 - depth * S)`` so overlapping occluders compose
    multiplicatively.
    """

    center_angle: float
    half_angle: float
    r_min: float
    r_max: float
    depth: float
    angular_taper: float = float(np.deg2rad(5.0))
    radial_taper: float = 0.2

    def mask(self, r, theta_rel):
        angle = np.abs(_wrap_arr(_wrap_arr(theta_rel) - self.center_angle))
        ang_inner = max(self.half_angle - self.angular_taper, 1e-6)
        angular = 1.0 - _smoothstep_arr(
            (angle - ang_inner) / max(self.angular_taper, 1e-6)
        )
        radial_taper = max(self.radial_taper, 1e-6)
        radial = _smoothstep_arr((r - self.r_min) / radial_taper)
        radial = radial * (
            1.0 - _smoothstep_arr((r - (self.r_max - radial_taper)) / radial_taper)
        )
        return np.clip(angular * radial, 0.0, 1.0)


@dataclass(frozen=True)
class PerceptionProfile:
    """Per-agent visibility geometry and attentiveness."""

    kind: str
    carrying: bool
    attentiveness: float
    fov_half_angle: float
    blind_half_angle: float
    fov_range: float
    blind_range: float
    r_blind_open: float
    r_blind_occluded: float
    a_blind: float
    trough_radius: float
    trough_depth: float
    trough_width: float
    fade: float
    body_radius: float
    occluders: tuple[BlindSector, ...] = ()

    def r_blind(self, theta_rel: float) -> float:
        w = _angular_weight(theta_rel, self)
        return self.r_blind_open + (self.r_blind_occluded - self.r_blind_open) * w

    def visibility_array(self, r, theta_rel):
        """Vectorised visibility; accepts scalars or arrays."""
        r_arr = np.asarray(r, dtype=float)
        th = np.asarray(theta_rel, dtype=float)
        w = _angular_weight(th, self)
        angular = 1.0 + (self.a_blind - 1.0) * w
        cutoff = self.r_blind_open + (self.r_blind_occluded - self.r_blind_open) * w
        radial = _smoothstep_arr((r_arr - cutoff) / max(self.fade, 1e-9))
        trough = 1.0 - self.trough_depth * np.exp(
            -((r_arr - self.trough_radius) / max(self.trough_width, 1e-9)) ** 2
        )
        range_tail = np.exp(
            -np.maximum(0.0, r_arr - self.fov_range) / max(self.fade, 1e-9)
        )
        vis = self.attentiveness * angular * radial * trough * range_tail
        for sector in self.occluders:
            vis = vis * (1.0 - sector.depth * sector.mask(r_arr, th))
        vis = np.where(r_arr < self.body_radius, 0.0, vis)
        return np.clip(vis, 0.0, 1.0)

    def visibility(self, r: float, theta_rel: float) -> float:
        """Continuous visibility in ``[0, 1]`` at range ``r``, bearing ``theta``."""
        return float(self.visibility_array(r, theta_rel))


# Reference-scale profile table: (r_open, r_occ, blind_deg, a_blind, trough_r,
# trough_depth).  Lengths are multiplied by arena / ARENA_REF at sampling time.
_BASE = {
    ("human", False): (1.2, 2.6, 40.0, (0.05, 0.15), 3.4, 0.26),
    ("human", True): (1.6, 3.4, 60.0, (0.02, 0.08), 4.2, 0.35),
    ("vehicle", False): (2.0, 4.0, 80.0, (0.02, 0.08), 5.0, 0.20),
}
_ATTENTION = {
    ("human", False): (0.45, 1.0),
    ("human", True): (0.35, 0.9),
    ("vehicle", False): (0.55, 1.0),
}

#: Forward field-of-view sampling: (range_ref_m, half_angle_deg). A load narrows
#: the worker's view; the vehicle camera sits higher and sees farther.
_FOV = {
    ("human", False): ((3.5, 5.5), (55.0, 65.0)),
    ("human", True): ((3.2, 4.8), (45.0, 60.0)),
    ("vehicle", False): ((6.0, 9.0), (50.0, 70.0)),
}


def sample_profile(
    rng: np.random.Generator,
    kind: str,
    carrying: bool,
    layout: C.Layout,
) -> PerceptionProfile:
    """Draw a per-agent profile. Lengths are sampled at reference scale."""
    if kind == "vehicle":
        carrying = False
    key = (kind, bool(carrying))
    r_open, r_occ, blind_deg, a_range, trough_r, trough_depth = _BASE[key]
    k = float(layout.k)

    lo, hi = _ATTENTION[key]
    attentiveness = lo + (hi - lo) * float(rng.beta(5.0, 2.0))

    angle_scale = float(rng.uniform(0.85, 1.2 if kind == "human" else 1.15))
    if carrying:
        angle_scale = float(rng.uniform(1.0, 1.35))
    blind_half = float(np.deg2rad(blind_deg) * angle_scale)

    r_open = float(r_open * k * rng.uniform(0.85, 1.15))
    r_occ = float(r_occ * k * angle_scale * rng.uniform(0.9, 1.1))
    body = float(C.BODY_RADIUS_REF[kind] * k)
    (fov_lo, fov_hi), (half_lo, half_hi) = _FOV[key]
    fov_range = float(k * rng.uniform(fov_lo, fov_hi))
    fov_half = float(np.deg2rad(rng.uniform(half_lo, half_hi)))
    occluders: tuple[BlindSector, ...] = ()
    if kind == "vehicle":
        occluders = (
            BlindSector(
                center_angle=0.0,
                half_angle=float(np.deg2rad(rng.uniform(25.0, 35.0))),
                r_min=body,
                # Physical blind zone: fixed extent *beyond the body surface*,
                # so doubling the keep-out radius does not stretch the bonnet.
                r_max=body + float(k * rng.uniform(1.1, 1.7)),
                depth=0.9,
                angular_taper=float(np.deg2rad(5.0)),
                radial_taper=max(0.3 * k, 1e-6),
            ),
        )
    elif carrying:
        occluders = (
            BlindSector(
                center_angle=float(np.deg2rad(rng.uniform(-25.0, 25.0))),
                half_angle=float(np.deg2rad(rng.uniform(20.0, 40.0))),
                r_min=body,
                r_max=body + float(k * rng.uniform(1.8, 2.6)),
                depth=float(rng.uniform(0.80, 0.95)),
                angular_taper=float(np.deg2rad(5.0)),
                radial_taper=max(0.25 * k, 1e-6),
            ),
        )
    return PerceptionProfile(
        kind=kind,
        carrying=bool(carrying),
        attentiveness=float(attentiveness),
        fov_half_angle=fov_half,
        blind_half_angle=min(blind_half, math.pi * 0.95),
        fov_range=fov_range,
        blind_range=max(float(layout.blind_range), r_occ + 1.0 * k),
        r_blind_open=r_open,
        r_blind_occluded=r_occ,
        a_blind=float(rng.uniform(*a_range)),
        trough_radius=float(trough_r * k * rng.uniform(0.9, 1.1)),
        trough_depth=float(trough_depth * rng.uniform(0.9, 1.1)),
        trough_width=max(0.4 * k, 1e-6),
        fade=max(0.2 * k, 1e-6),
        body_radius=body,
        occluders=occluders,
    )


def default_profile(kind: str, layout: C.Layout, carrying: bool = False) -> PerceptionProfile:
    """Deterministic profile for replay/CMOT data that has no sampled agent."""
    key = (kind, bool(carrying) and kind == "human")
    r_open, r_occ, blind_deg, a_range, trough_r, trough_depth = _BASE[key]
    k = float(layout.k)
    body = float(C.BODY_RADIUS_REF[kind] * k)
    (fov_lo, fov_hi), (half_lo, half_hi) = _FOV[key]
    fov_range = float(k * 0.5 * (fov_lo + fov_hi))
    fov_half = float(np.deg2rad(0.5 * (half_lo + half_hi)))
    occluders: tuple[BlindSector, ...] = ()
    if kind == "vehicle":
        occluders = (
            BlindSector(
                center_angle=0.0, half_angle=float(np.deg2rad(30.0)),
                r_min=body, r_max=body + 1.4 * k, depth=0.9,
                angular_taper=float(np.deg2rad(5.0)),
                radial_taper=max(0.3 * k, 1e-6),
            ),
        )
    elif carrying:
        occluders = (
            BlindSector(
                center_angle=0.0, half_angle=float(np.deg2rad(30.0)),
                r_min=body, r_max=body + 2.2 * k, depth=0.88,
                angular_taper=float(np.deg2rad(5.0)),
                radial_taper=max(0.25 * k, 1e-6),
            ),
        )
    return PerceptionProfile(
        kind=kind,
        carrying=bool(carrying and kind == "human"),
        attentiveness=1.0,
        fov_half_angle=fov_half,
        blind_half_angle=float(np.deg2rad(blind_deg)),
        fov_range=fov_range,
        blind_range=max(float(layout.blind_range), r_occ * k + 1.0 * k),
        r_blind_open=float(r_open * k),
        r_blind_occluded=float(r_occ * k),
        a_blind=float(np.mean(a_range)),
        trough_radius=float(trough_r * k),
        trough_depth=float(trough_depth),
        trough_width=max(0.4 * k, 1e-6),
        fade=max(0.2 * k, 1e-6),
        body_radius=body,
        occluders=occluders,
    )


def in_fov(profile: PerceptionProfile, r: float, theta_rel: float) -> bool:
    return abs(_wrap(theta_rel)) <= profile.fov_half_angle and r <= profile.fov_range


def in_blindspot(profile: PerceptionProfile, r: float, theta_rel: float) -> bool:
    return (
        abs(_wrap(theta_rel)) >= math.pi - profile.blind_half_angle
        and r <= profile.blind_range
    )


def in_occluder(profile: PerceptionProfile, r: float, theta_rel: float) -> bool:
    """True inside any range-limited front occluder (bonnet/load)."""
    return any(sector.mask(r, theta_rel) > 0.5 for sector in profile.occluders)


#: Discrete awareness states shared by the metric and the planner.
#: ``BLIND``  -- the robot is in the agent's rear blind sector or behind an
#:               occluder (bonnet / carried load);
#: ``SEEN``   -- the robot is inside the agent's forward field of view;
#: ``NEUTRAL`` -- neither (side-on, or beyond both ranges).
BLIND = -1
NEUTRAL = 0
SEEN = 1


def visibility_state(profile: PerceptionProfile, r: float, theta_rel: float) -> int:
    """Discrete awareness state of the robot in one agent's frame.

    This is the single predicate used both for the closed-loop blindspot metric
    and for the planner's predicted cost, so the two can never drift apart.
    Occupancy is geometric: it does not depend on ``attentiveness`` (that only
    modulates yielding). An occluder inside the forward cone counts as blind,
    which is the bonnet/load dead zone a machine must clear before moving.
    """
    if in_blindspot(profile, r, theta_rel) or in_occluder(profile, r, theta_rel):
        return BLIND
    if in_fov(profile, r, theta_rel):
        return SEEN
    return NEUTRAL


def visibility_state_array(profile: PerceptionProfile, r, theta_rel) -> np.ndarray:
    """Vectorised :func:`visibility_state`; returns int8 ``(-1, 0, 1)``."""
    r_arr = np.asarray(r, dtype=float)
    th = np.asarray(theta_rel, dtype=float)
    angle = np.abs(_wrap_arr(th))
    rear = (angle >= math.pi - profile.blind_half_angle) & (r_arr <= profile.blind_range)
    cone = (angle <= profile.fov_half_angle) & (r_arr <= profile.fov_range)
    occluded = np.zeros(r_arr.shape, dtype=bool)
    for sector in profile.occluders:
        occluded |= sector.mask(r_arr, th) > 0.5
    state = np.full(r_arr.shape, NEUTRAL, dtype=np.int8)
    state[cone] = SEEN
    state[rear | occluded] = BLIND
    return state


def visibility_features(
    ego_pos: np.ndarray,
    ego_theta: float,
    target_pos: np.ndarray,
    profile: PerceptionProfile,
    arena: float,
) -> np.ndarray:
    """Analytic scalar features for one target in one ego frame."""
    delta = np.asarray(target_pos, dtype=float) - np.asarray(ego_pos, dtype=float)
    r = float(np.linalg.norm(delta))
    theta_rel = _wrap(float(np.arctan2(delta[1], delta[0])) - ego_theta)
    return np.array(
        [
            r / arena,
            math.sin(theta_rel),
            math.cos(theta_rel),
            profile.visibility(r, theta_rel),
            profile.r_blind(theta_rel) / arena,
            float(in_blindspot(profile, r, theta_rel)),
            profile.attentiveness,
            float(profile.carrying),
            profile.blind_half_angle / math.pi,
            profile.r_blind_occluded / arena,
        ],
        dtype=np.float32,
    )


def observation_visibility(obs) -> np.ndarray:
    """Visibility of the robot in each agent's frame, with default profiles.

    Used when an :class:`~construction_nav.env.Observation` was built outside the
    native environment (for example a CMOT replay) and has no stored features.
    """
    arena = float(obs.arena)
    layout = C.Layout.for_arena(arena)
    rows = []
    for i, kind in enumerate(obs.agent_kind):
        profile = default_profile(kind, layout)
        rows.append(
            visibility_features(
                obs.agent_pos[i], float(obs.agent_theta[i]),
                obs.robot_pos, profile, arena,
            )
        )
    if not rows:
        return np.zeros((0, VIS_FEATURES), dtype=np.float32)
    return np.stack(rows, axis=0)


def rdf_counts(
    ego_pos: np.ndarray,
    ego_theta: float,
    points: np.ndarray,
    profile: PerceptionProfile,
    r_max: float,
    n_r: int = 24,
    n_theta: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Radial/angular counts for one ego frame.

    Returns ``(counts, visibility_grid)`` with shapes ``(n_r, n_theta)``.
    The caller aggregates counts across frames before forming ``g``.
    """
    counts = np.zeros((n_r, n_theta), dtype=float)
    vis = np.zeros((n_r, n_theta), dtype=float)
    r_edges = np.linspace(0.0, r_max, n_r + 1)
    t_edges = np.linspace(-math.pi, math.pi, n_theta + 1)
    for pos in np.asarray(points, dtype=float):
        delta = pos - np.asarray(ego_pos, dtype=float)
        r = float(np.linalg.norm(delta))
        if r < 1e-9 or r > r_max:
            continue
        theta = _wrap(float(np.arctan2(delta[1], delta[0])) - ego_theta)
        ri = min(int(np.searchsorted(r_edges, r, side="right") - 1), n_r - 1)
        ti = min(int(np.searchsorted(t_edges, theta, side="right") - 1), n_theta - 1)
        counts[ri, ti] += 1.0
        vis[ri, ti] += profile.visibility(r, theta)
    # Normalise the accumulated visibility by the number of points that fell in
    # each bin; empty bins keep zero.
    nz = counts > 0
    vis[nz] /= counts[nz]
    return counts, vis


def rdf_from_counts(
    counts: np.ndarray,
    vis: np.ndarray,
    r_max: float,
    rho0: float,
    r_ref: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Form ``g_agent`` and the 1/r sensor envelope from aggregated counts."""
    n_r, n_theta = counts.shape
    r_edges = np.linspace(0.0, r_max, n_r + 1)
    t_edges = np.linspace(-math.pi, math.pi, n_theta + 1)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    d_theta = t_edges[1] - t_edges[0]
    area = r_centers[:, None] * (r_edges[1] - r_edges[0]) * d_theta
    g_agent = counts / np.maximum(rho0 * area, 1e-12)
    g_sensor = vis * g_agent * (r_ref / np.maximum(r_centers[:, None], 1e-9))
    return g_agent, g_sensor

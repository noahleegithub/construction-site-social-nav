"""Schematic MotionDiffuser-style prediction graphics.

These are *illustrative* figures, not real model output: a synthetic multimodal
sampler stands in for MotionDiffuser so the graphics can be produced without a
checkpoint, dataset, or GPU. Two static figures are written:

    diffusion_sequence  - reverse diffusion where sampled forward-reachable
                          endpoints converge onto a few final paths for one
                          focus agent, conditioned on the local map patch and
                          the agents' fields of view / blind sectors.
    pipeline            - the diffusion and Trajectron++ heads over one shared
                          encoder of histories, map patches and visibility
                          features, framed for the construction site.

Ported from ``visualize_predictions.py``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from construction_nav import config as C
from construction_nav.entities import Agent, Scene
from construction_nav.graph import (
    arc_lengths,
    point_on_polyline,
    project_arc_length,
    route_points,
)
from construction_nav.perception import (
    BLIND,
    default_profile,
    visibility_state,
)
from construction_nav.render import (
    STYLE,
    draw_blindspot,
    draw_fov_cone,
    draw_occluders,
    render_arena_backdrop,
)

HORIZON_STEPS = 16                 # forecast horizon H
DT = 0.5                           # seconds per step
N_SAMPLES = 16                     # trajectories sampled at t = T
FINAL_MODES_MAX = 3                # samples converge to a random 1..3 paths
DIFFUSION_STEPS = 5                # panels in the denoising sequence
NOMINAL_SPEED = {"human": 1.2, "vehicle": 3.0}   # m/s
ENDPOINT_RANGE = (5.0, 25.0)       # meters, forward-reachable endpoint band
ENDPOINT_HALF_ANGLE = np.deg2rad(60.0)
ZOOM_RADIUS = 18.0                 # meters, half-width of the zoomed crop


@dataclass
class Mode:
    """One sampled future trajectory (a diffusion mode)."""

    weight: float
    positions: np.ndarray           # (H, 2) meters
    speed_scale: float
    dwell_fraction: float
    lateral: float


def _focus_agent(scene: Scene) -> Agent:
    """Pick the moving agent with the longest route (best figure subject)."""
    moving = [a for a in scene.agents if a.state == "moving"]
    pool = moving or list(scene.agents)

    def route_len(agent: Agent) -> float:
        pts = route_points(scene, agent.route)
        return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))

    return max(pool, key=route_len)


def _arc_position(points: np.ndarray, pos: np.ndarray) -> float:
    return project_arc_length(points, pos)


def sample_modes(
    scene: Scene,
    agent: Agent,
    rng: np.random.Generator,
    n_modes: int = FINAL_MODES_MAX,
    horizon: int = HORIZON_STEPS,
    dt: float = DT,
) -> list[Mode]:
    """Sample multimodal futures by rolling the agent along its route with
    per-mode speed, dwell, and lateral variation."""
    points = route_points(scene, agent.route)
    cum, _ = arc_lengths(points)
    total = float(cum[-1])
    s0 = _arc_position(points, agent.pos)
    speed = NOMINAL_SPEED[agent.kind]
    horizon_time = horizon * dt

    weights = rng.dirichlet(np.ones(n_modes))
    modes: list[Mode] = []
    for k in range(n_modes):
        speed_scale = rng.uniform(0.5, 1.5)
        dwell_fraction = rng.uniform(0.0, 0.7)
        lateral = rng.uniform(-1.5, 1.5)
        positions = np.zeros((horizon, 2))
        for j in range(horizon):
            t = (j + 1) * dt
            moving_time = max(0.0, t - dwell_fraction * horizon_time)
            s = min(total, s0 + speed * speed_scale * moving_time)
            pos, heading = point_on_polyline(points, s)
            normal = np.array([-heading[1], heading[0]])
            positions[j] = pos + normal * lateral
        modes.append(Mode(weight=float(weights[k]), positions=positions,
                          speed_scale=speed_scale, dwell_fraction=dwell_fraction,
                          lateral=lateral))
    return modes


def sample_endpoints(
    scene: Scene,
    agent: Agent,
    rng: np.random.Generator,
    n_samples: int = N_SAMPLES,
) -> np.ndarray:
    """Sample endpoints in the agent's forward-reachable region (inside arena)."""
    arena = scene.arena_size
    lo, hi = ENDPOINT_RANGE
    # Scale the reachable band with the arena (small arenas -> shorter reach).
    k = arena / 60.0
    lo, hi = lo * k, hi * k
    endpoints = np.zeros((n_samples, 2))
    for i in range(n_samples):
        for _ in range(200):
            distance = rng.uniform(lo, hi)
            angle = rng.uniform(-ENDPOINT_HALF_ANGLE, ENDPOINT_HALF_ANGLE)
            direction = _rotate(agent.heading, angle)
            endpoint = agent.pos + direction * distance
            if np.all(endpoint >= 1.0) and np.all(endpoint <= arena - 1.0):
                endpoints[i] = endpoint
                break
        else:
            endpoints[i] = np.clip(endpoint, 1.0, arena - 1.0)
    return endpoints


def _rotate(vector: np.ndarray, angle: float) -> np.ndarray:
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([cos * vector[0] - sin * vector[1], sin * vector[0] + cos * vector[1]])


def bezier_path(
    start: np.ndarray,
    start_heading: np.ndarray,
    end: np.ndarray,
    n_steps: int = HORIZON_STEPS,
) -> np.ndarray:
    """Cubic Bezier from ``start`` to ``end`` leaving along ``start_heading`` and
    arriving along the start->end direction, sampled at ``n_steps`` waypoints."""
    delta = end - start
    distance = float(np.linalg.norm(delta))
    end_heading = delta / distance if distance > 1e-9 else start_heading
    control = 0.35 * distance
    p0 = start
    p1 = start + start_heading * control
    p2 = end - end_heading * control
    p3 = end
    t = np.linspace(0.0, 1.0, n_steps)[:, None]
    return ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1
            + 3 * (1 - t) * t**2 * p2 + t**3 * p3)


def assign_modes(endpoints: np.ndarray, mode_ends: np.ndarray) -> np.ndarray:
    """Assign each sample to its nearest mode, guaranteeing every mode is used."""
    n_modes = len(mode_ends)
    distances = np.linalg.norm(endpoints[:, None, :] - mode_ends[None, :, :], axis=2)
    assign = np.argmin(distances, axis=1)
    counts = np.bincount(assign, minlength=n_modes)
    for k in np.where(counts == 0)[0]:
        for i in np.argsort(distances[:, k]):
            if counts[assign[i]] > 1:
                counts[assign[i]] -= 1
                assign[i] = k
                counts[k] += 1
                break
    return assign


def converge_sequence(
    initial_paths: np.ndarray,
    clean_paths: np.ndarray,
    n_steps: int = DIFFUSION_STEPS,
) -> list[np.ndarray]:
    """Fake reverse diffusion: interpolate each sampled path toward its assigned
    clean (mode) path with a cosine schedule."""
    steps: list[np.ndarray] = []
    for i in range(n_steps):
        alpha = 0.5 * (1.0 - np.cos(np.pi * i / (n_steps - 1))) if n_steps > 1 else 1.0
        steps.append((1.0 - alpha) * initial_paths + alpha * clean_paths)
    return steps


def render_diffusion_sequence(
    scene: Scene,
    out_dir: str | os.PathLike,
    n_samples: int = N_SAMPLES,
    final_modes_max: int = FINAL_MODES_MAX,
    n_steps: int = DIFFUSION_STEPS,
    dpi: int = 300,
) -> list[Path]:
    rng = np.random.default_rng(scene.seed + 101)
    agent = _focus_agent(scene)
    arena = scene.arena_size

    backdrop = plt.imread(render_arena_backdrop(scene, out_dir))

    endpoints = sample_endpoints(scene, agent, rng, n_samples)
    initial_paths = np.stack([bezier_path(agent.pos, agent.heading, e) for e in endpoints])

    n_final = int(rng.integers(1, final_modes_max + 1))
    modes = sample_modes(scene, agent, rng, n_modes=n_final)
    mode_ends = np.array([m.positions[-1] for m in modes])
    assign = assign_modes(endpoints, mode_ends)
    clean_paths = np.stack([modes[k].positions for k in assign])
    steps = converge_sequence(initial_paths, clean_paths, n_steps)

    colors = plt.cm.tab10(np.linspace(0.0, 1.0, n_final))

    half = ZOOM_RADIUS * (arena / 60.0)
    center = agent.pos if arena >= 2 * half else np.full(2, arena / 2.0)
    center = np.clip(center, half, arena - half) if arena >= 2 * half else center
    lo = center - half
    hi = center + half

    # The visibility branch is conditioned on each agent's own profile, so show
    # the per-agent FOV / blind sectors the encoder actually sees, and flag the
    # neighbour whose blind sector contains the focus agent.
    def _focus_is_blind(other) -> bool:
        profile = getattr(other, "profile", None) or default_profile(
            other.kind, scene.resolved_layout, getattr(other, "carrying", False)
        )
        delta = agent.pos - other.pos
        r = float(np.linalg.norm(delta))
        theta = float(np.arctan2(delta[1], delta[0])) - other.theta
        return visibility_state(profile, r, theta) == BLIND

    road_map = getattr(scene, "road_map", None)
    patch = None
    if road_map is not None and road_map.has_geometry:
        patch = road_map.patch(
            agent.pos, agent.heading,
            C.MAP_CONTEXT_FRAC * arena, C.MAP_PATCH,
        )

    fig, axes = plt.subplots(1, n_steps, figsize=(3.1 * n_steps, 3.9))
    if n_steps == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.imshow(backdrop, extent=[0, arena, 0, arena], origin="upper",
                  interpolation="bilinear", zorder=0)
        for other in scene.agents:
            draw_fov_cone(ax, other)
            draw_blindspot(ax, other)
            draw_occluders(ax, other)
        trajectory = steps[i]
        for s in range(n_samples):
            ax.plot(trajectory[s, :, 0], trajectory[s, :, 1],
                    color=colors[assign[s]], linewidth=1.3, alpha=0.6, zorder=5)
        for other in scene.agents:
            if other is agent:
                continue
            edge = "#d32f2f" if _focus_is_blind(other) else "white"
            ax.plot(other.pos[0], other.pos[1],
                    marker="o" if other.kind == "human" else "s",
                    markersize=5.5, markerfacecolor=STYLE[other.kind]["color"],
                    markeredgecolor=edge, markeredgewidth=1.6, zorder=8)
        ax.plot(agent.pos[0], agent.pos[1], marker="o", markersize=6,
                markerfacecolor="black", markeredgecolor="white", zorder=9)
        ax.annotate("", xy=agent.pos + agent.heading * 2.5 * (arena / 60.0),
                    xytext=agent.pos,
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4), zorder=9)
        ax.set_xlim(float(lo[0]), float(hi[0]))
        ax.set_ylim(float(lo[1]), float(hi[1]))
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        if patch is not None and i == 0:
            inset = ax.inset_axes([0.68, 0.04, 0.30, 0.30])
            inset.imshow(patch, origin="lower", cmap="RdYlGn", vmin=-1.0, vmax=1.0)
            inset.set_xticks([])
            inset.set_yticks([])
            inset.set_title("map patch", fontsize=6, pad=2)
            inset.patch.set_alpha(0.92)
        if i == 0:
            ax.text(0.02, 0.98, "red edge: focus in blind sector",
                    transform=ax.transAxes, ha="left", va="top", fontsize=6.5,
                    color="#b71c1c")

        fraction = 1.0 - i / (n_steps - 1) if n_steps > 1 else 0.0
        if i == 0:
            ax.set_title("t = T", fontsize=10)
        elif i == n_steps - 1:
            ax.set_title("t = 0", fontsize=10)
        else:
            ax.set_title(f"t = {fraction:g}T", fontsize=10)

    handles = [plt.Line2D([], [], color=colors[k], lw=2, label="") for k in range(n_final)]
    fig.legend(handles=handles, loc="lower center", ncol=n_final, frameon=False, fontsize=8)
    fig.suptitle("MotionDiffuser - Reverse Diffusion Process\n"
                 "conditioned on the ego-centric map patch and per-agent "
                 f"visibility / blind sectors\n"
                 f"focus agent: {agent.kind}, seed={scene.seed}", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    return _save(fig, out_dir, "diffusion_sequence", dpi)


def render_pipeline(out_dir: str | os.PathLike, dpi: int = 300) -> list[Path]:
    """Both learned pipelines over one shared map / visibility encoder.

    The two heads differ in how they produce futures (DDIM denoising vs a
    K-anchor decoder), but both are conditioned on the same three inputs: agent
    histories, the ego-centric road/off-road patch, and per-agent visibility /
    blindspot features.
    """
    fig, ax = plt.subplots(figsize=(15, 7.4))
    ax.set_xlim(0, 15)
    ax.set_ylim(0.4, 7.6)
    ax.axis("off")

    def box(x, y, w, h, title, detail, face, title_size=9.0, detail_size=6.9):
        ax.add_patch(
            FancyBboxPatch((x, y), w, h,
                           boxstyle="round,pad=0.06,rounding_size=0.10",
                           linewidth=1.3, edgecolor="#37474f",
                           facecolor=face, zorder=2)
        )
        ax.text(x + w / 2.0, y + h - 0.30, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", zorder=3)
        ax.text(x + w / 2.0, y + (h - 0.55) / 2.0, detail, ha="center",
                va="center", fontsize=detail_size, color="#455a64", zorder=3)

    def arrow(xy0, xy1, rad=0.0):
        ax.add_patch(
            FancyArrowPatch(xy0, xy1, arrowstyle="-|>", mutation_scale=14,
                            linewidth=1.3, color="#37474f", zorder=1,
                            connectionstyle=f"arc3,rad={rad}")
        )

    inputs = [
        (5.55, "Agent histories",
         "(T x 2) positions + velocity\n+ kind / state embeddings\n\u2192 GRU"),
        (3.65, "Ego-centric map patch",
         "32 x 32 road / off-road,\nheading-aligned per entity\n\u2192 CNN"),
        (1.75, "Visibility / blindspots",
         "10-D: range, bearing, V,\nr_blind, blind flag, carrying\n\u2192 MLP"),
    ]
    for y, title, detail in inputs:
        box(0.25, y, 3.0, 1.35, title, detail, "#e3f2fd")
        arrow((3.25, y + 0.675), (3.55, 4.1), rad=0.06 if y > 4.0 else -0.06)

    box(3.55, 3.35, 2.35, 1.5, "Shared encoder",
        "permutation-invariant\nTransformer over all entities\n"
        "(map + visibility branches shared)",
        "#eceff1", title_size=9.0, detail_size=6.8)

    x0, width, gap = 6.35, 2.55, 0.25
    xs = [x0 + i * (width + gap) for i in range(3)]

    diff = [
        ("CV-residual target",
         "future \u2212 constant-velocity\nprior, standardised\nto unit variance"),
        ("DDIM denoising",
         "x0-prediction, cosine\nschedule, reverse steps\nfrom Gaussian noise"),
        ("Guided joint sampling",
         "robot-plan inpainting,\n$D_S$ safe-set projection,\njoint decode for all agents"),
    ]
    traj = [
        ("Mode / anchor decoder",
         "K = 20 anchor futures\nper entity"),
        ("Mode probabilities",
         "softmax over anchors\n(multimodal weights)"),
        ("Planner interface",
         "best-of-K / weighted modes\nscored with the time-budget $J$"),
    ]
    rows = [
        (5.40, "Diffusion predictor (K = 6)", diff, "#e8f5e9", -0.16),
        (1.10, "Trajectron++ predictor (K = 20)", traj, "#fff3e0", 0.16),
    ]
    for y, label, steps, face, rad in rows:
        ax.text(x0, y + 1.92, label, ha="left", va="bottom",
                fontsize=9.5, fontweight="bold", color="#263238")
        for x, (title, detail) in zip(xs, steps):
            box(x, y, width, 1.75, title, detail, face, detail_size=6.8)
        arrow((5.9, 4.55 if y > 4 else 3.65),
              (x0, y + 1.75 / 2.0), rad=rad)
        for i in range(2):
            arrow((xs[i] + width, y + 0.875), (xs[i + 1], y + 0.875))

    fig.suptitle(
        "Conditioned joint forecasting: one shared map / visibility encoder, "
        "two predictor heads", fontsize=12, y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, out_dir, "pipeline", dpi)


def _save(fig, out_dir: str | os.PathLike, name: str, dpi: int) -> list[Path]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    png = out_path / f"{name}.png"
    pdf = out_path / f"{name}.pdf"
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]

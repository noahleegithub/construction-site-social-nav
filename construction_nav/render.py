"""Static matplotlib rendering of a construction worksite scene.

Ported from ``visualize_scene.py``. Draws the graph-structured worksite
(highways, junctions, workstations), heterogeneous agents with vision cones and
blindspots, and the robot with its route and goal.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon, Rectangle, Wedge
from matplotlib.transforms import Affine2D

from construction_nav import config as C
from construction_nav.entities import Agent, Highway, Scene
from construction_nav.graph import route_points

STYLE = {
    "human": {"color": "#1f6feb", "size": 0.55},
    "vehicle": {"color": "#d2762b", "size": 1.6},
    "working_alpha": 0.4,
    "moving_alpha": 1.0,
    "fov_color": "#f2c744",
    "blind_color": "#c0392b",
    "hazard_face": "#e74c3c",
    "junction_color": "#37474f",
    "highway": {"face": "#dfe6ea", "edge": "#90a4ae"},
    "road": {"face": "#c7c2b8", "edge": "#8a8378"},
    "walkable": {"face": "#e6e1d6", "edge": "#b9b1a3"},
    "robot_color": "#27ae60",
    "goal_color": "#f1c40f",
}


# ---------------------------------------------------------------------------
# Environment layers
# ---------------------------------------------------------------------------


def draw_hazard_field(ax, arena: float) -> None:
    """Off-highway ground is high-risk; corridors are carved out on top."""
    ax.add_patch(
        Rectangle(
            (0.0, 0.0),
            arena,
            arena,
            facecolor=STYLE["hazard_face"],
            edgecolor=STYLE["hazard_face"],
            alpha=0.12,
            hatch="///",
            linewidth=0.0,
            zorder=0,
            label="off-highway high-risk area",
        )
    )


def _corridor_quad(p_u: np.ndarray, p_v: np.ndarray, width: float) -> np.ndarray:
    direction = p_v - p_u
    length = np.linalg.norm(direction)
    normal = np.array([-direction[1], direction[0]]) / max(length, 1e-9)
    half = normal * (width / 2.0)
    return np.array([p_u + half, p_v + half, p_v - half, p_u - half])


def draw_road_area(ax, road, scene: Scene) -> None:
    """Fill a real-world road/walkable polygon (CMOT replay scenes)."""
    style = STYLE["road"] if road.kind == "road" else STYLE["walkable"]
    ax.add_patch(
        Polygon(
            road.polygon,
            closed=True,
            facecolor=style["face"],
            edgecolor=style["edge"],
            linewidth=0.8,
            alpha=1.0,
            zorder=1.2,
            label=road.label or None,
        )
    )


def draw_highway(ax, highway: Highway, scene: Scene) -> None:
    style = STYLE["highway"]
    p_u = scene.nodes[highway.u].pos
    p_v = scene.nodes[highway.v].pos
    quad = _corridor_quad(p_u, p_v, highway.width)

    ax.add_patch(
        Polygon(
            quad,
            closed=True,
            facecolor=style["face"],
            edgecolor="none",
            linewidth=0.0,
            antialiased=False,
            alpha=1.0,
            zorder=1.4,
        )
    )
    if C.SHOW_CENTERLINES:
        ax.plot(
            [p_u[0], p_v[0]],
            [p_u[1], p_v[1]],
            linestyle=(0, (6, 4)),
            color=style["edge"],
            linewidth=0.7,
            alpha=0.6,
            zorder=1.5,
        )


def draw_junctions(ax, scene: Scene) -> None:
    hubs = np.array([n.pos for n in scene.nodes if n.role == "junction"])
    if len(hubs):
        ax.plot(
            hubs[:, 0], hubs[:, 1],
            marker="o", markersize=5, linestyle="none",
            markerfacecolor=STYLE["junction_color"],
            markeredgecolor="white", markeredgewidth=0.6,
            zorder=4, label="intersection",
        )


def draw_workstations(ax, scene: Scene) -> None:
    for kind, label in (("human", "human workstation"), ("vehicle", "vehicle workstation")):
        pts = np.array([n.pos for n in scene.nodes if n.role == "workstation" and n.kind == kind])
        if len(pts):
            ax.plot(
                pts[:, 0], pts[:, 1],
                marker="s", markersize=9, linestyle="none",
                markerfacecolor=STYLE[kind]["color"],
                markeredgecolor="black", markeredgewidth=0.6,
                zorder=4.5, label=label,
            )


# ---------------------------------------------------------------------------
# Dynamic layers
# ---------------------------------------------------------------------------


def draw_fov_cone(ax, agent: Agent, fov_range: float = C.FOV_RANGE_REF) -> None:
    center = agent.heading_deg
    profile = getattr(agent, "profile", None)
    half = profile.fov_half_angle if profile is not None else C.FOV_HALF_ANGLE
    reach = profile.fov_range if profile is not None else fov_range
    ax.add_patch(
        Wedge(
            agent.pos, reach,
            center - np.rad2deg(half),
            center + np.rad2deg(half),
            facecolor=STYLE["fov_color"], edgecolor="none", alpha=0.2, zorder=3,
        )
    )


def draw_blindspot(ax, agent: Agent, blind_range: float = C.BLIND_RANGE_REF) -> None:
    center = agent.heading_deg + 180.0
    profile = getattr(agent, "profile", None)
    half_angle = (
        profile.blind_half_angle if profile is not None
        else C.BLIND_HALF_ANGLE[agent.kind]
    )
    reach = profile.blind_range if profile is not None else blind_range
    ax.add_patch(
        Wedge(
            agent.pos, reach,
            center - np.rad2deg(half_angle),
            center + np.rad2deg(half_angle),
            facecolor=STYLE["blind_color"], edgecolor=STYLE["blind_color"],
            alpha=0.16, hatch="xx", linewidth=0.0, zorder=3,
        )
    )


def draw_occluders(ax, agent: Agent) -> None:
    """Draw range-limited front occluders (bonnet, carried load)."""
    profile = getattr(agent, "profile", None)
    if profile is None:
        return
    for sector in profile.occluders:
        center = agent.heading_deg + np.rad2deg(sector.center_angle)
        ax.add_patch(
            Wedge(
                agent.pos, sector.r_max,
                center - np.rad2deg(sector.half_angle),
                center + np.rad2deg(sector.half_angle),
                width=max(sector.r_max - sector.r_min, 1e-6),
                facecolor=STYLE["blind_color"], edgecolor=STYLE["blind_color"],
                alpha=0.28, hatch="//", linewidth=0.0, zorder=4,
            )
        )


def body_scale(scene: Scene) -> float:
    """Uniform scale from the 60 m reference site to this scene's arena.

    Body/arrow sizes in ``STYLE`` are metres at the reference site; every figure
    must multiply them by this so a miniature site does not draw arena-sized
    agents.
    """
    return scene.arena_size / C.ARENA_REF


def draw_keepout(
    ax,
    pos,
    d_s: float,
    d_c: float,
    *,
    color: str,
    alpha: float = 0.75,
    lw_s: float = 1.2,
    lw_c: float = 1.0,
    zorder: float = 5.0,
    labels: tuple[str | None, str | None] = (None, None),
) -> None:
    """Draw the doubled keep-out geometry: solid ``D_S``, dashed ``D_C``."""
    ax.add_patch(
        Circle(
            pos, d_c, fill=False, edgecolor=color, linestyle="--",
            linewidth=lw_c, alpha=alpha, zorder=zorder, label=labels[1],
        )
    )
    ax.add_patch(
        Circle(
            pos, d_s, fill=False, edgecolor=color, linestyle="-",
            linewidth=lw_s, alpha=alpha, zorder=zorder, label=labels[0],
        )
    )


def draw_agent(ax, agent: Agent, scale: float = 1.0, show_keepout: bool = False) -> None:
    color = STYLE[agent.kind]["color"]
    alpha = STYLE["working_alpha"] if agent.state == "working" else STYLE["moving_alpha"]

    if show_keepout:
        draw_keepout(
            ax, agent.pos, agent.D_S, agent.D_C,
            color=color, alpha=0.45, lw_s=0.9, lw_c=0.8, zorder=3,
        )

    if agent.kind == "human":
        marker = Circle(
            agent.pos, STYLE["human"]["size"] * scale, transform=ax.transData
        )
        marker.set_facecolor(color)
        marker.set_alpha(alpha)
        marker.set_zorder(7)
        ax.add_patch(marker)
    else:
        if agent.footprint is not None:
            # Real-world replay: the footprint is already in scene metres.
            length, width = agent.footprint
        else:
            length = 2.6 * STYLE["vehicle"]["size"] / 1.6 * scale
            width = 1.3 * STYLE["vehicle"]["size"] / 1.6 * scale
        rect = Rectangle(
            (-length / 2.0, -width / 2.0), length, width,
            facecolor=color, edgecolor="black", linewidth=0.5,
            alpha=alpha, zorder=7,
        )
        rect.set_transform(
            Affine2D().rotate_deg(agent.heading_deg).translate(*agent.pos) + ax.transData
        )
        ax.add_patch(rect)

    if agent.state == "moving":
        ax.annotate(
            "",
            xy=agent.pos + agent.heading * 2.2 * scale,
            xytext=agent.pos,
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, alpha=alpha),
            zorder=7.5,
        )


def draw_robot_route(ax, scene: Scene) -> None:
    """The robot's full planned route plus its final goal marker.

    Drawn without the body so animations can add their own moving robot. The
    route is the whole itinerary (every leg), marked with a single star at the
    goal the run actually finishes at.
    """
    route = route_points(scene, scene.planned_route)
    ax.plot(
        route[:, 0], route[:, 1],
        linestyle=(0, (5, 5)), color=STYLE["goal_color"], linewidth=1.6,
        zorder=6, label="robot route",
    )
    goal = scene.final_goal_pos
    ax.plot(
        goal[0], goal[1],
        marker="*", markersize=22,
        markerfacecolor=STYLE["goal_color"], markeredgecolor="black",
        markeredgewidth=0.8, zorder=9, label="goal",
    )


def draw_robot_body(ax, scene: Scene, show_keepout: bool = True) -> None:
    """The robot itself: a green circle the same size as a human."""
    scale = body_scale(scene)
    if show_keepout:
        radii = scene.resolved_layout.robot_radii
        draw_keepout(
            ax, scene.robot_pos, radii["D_S"], radii["D_C"],
            color=STYLE["robot_color"], alpha=0.9, lw_s=1.6, lw_c=1.2,
            zorder=8,
            labels=("robot $D_S$", "robot $D_C$"),
        )
    body = Circle(
        scene.robot_pos,
        STYLE["human"]["size"] * scale,
        facecolor=STYLE["robot_color"],
        edgecolor="black",
        linewidth=0.5,
        zorder=9,
        label="robot",
    )
    ax.add_patch(body)
    ax.annotate(
        "",
        xy=scene.robot_pos + scene.robot_heading * 3.2 * scale,
        xytext=scene.robot_pos,
        arrowprops=dict(arrowstyle="-|>", color=STYLE["robot_color"], lw=2.0),
        zorder=9,
    )


def draw_robot_goal(ax, scene: Scene, show_keepout: bool = True) -> None:
    """Route, goal and robot body, for a static scene figure."""
    draw_robot_route(ax, scene)
    draw_robot_body(ax, scene, show_keepout=show_keepout)


def _legend_handles(show_cones: bool, show_keepout: bool = True) -> list:
    handles = [
        Line2D([], [], marker="s", linestyle="none", markersize=8,
               markerfacecolor=STYLE["human"]["color"], markeredgecolor="black",
               label="human workstation"),
        Line2D([], [], marker="s", linestyle="none", markersize=8,
               markerfacecolor=STYLE["vehicle"]["color"], markeredgecolor="black",
               label="vehicle workstation"),
    ]
    if C.SHOW_JUNCTIONS:
        handles.append(
            Line2D([], [], marker="o", linestyle="none", markersize=6,
                   markerfacecolor=STYLE["junction_color"], markeredgecolor="white",
                   label="intersection")
        )
    handles += [
        Patch(facecolor=STYLE["highway"]["face"], edgecolor="none", label="highway"),
        Patch(facecolor=STYLE["hazard_face"], alpha=0.15, hatch="///",
              edgecolor=STYLE["hazard_face"], label="off-highway high-risk area"),
        Line2D([], [], marker="o", linestyle="none", markersize=7,
               markerfacecolor=STYLE["human"]["color"], markeredgecolor="none",
               label="human agent"),
        Line2D([], [], marker="s", linestyle="none", markersize=7,
               markerfacecolor=STYLE["vehicle"]["color"], markeredgecolor="black",
               label="vehicle agent"),
        Line2D([], [], marker="o", linestyle="none", markersize=7,
               markerfacecolor=STYLE["robot_color"], markeredgecolor="black",
               label="robot"),
        Line2D([], [], marker="*", linestyle="none", markersize=11,
               markerfacecolor=STYLE["goal_color"], markeredgecolor="black",
               label="goal"),
        Line2D([], [], color=STYLE["goal_color"], linestyle=(0, (5, 5)), label="robot route"),
    ]
    if show_keepout:
        handles += [
            Line2D([], [], color="#555555", linestyle="-", linewidth=1.2,
                   label=r"$D_S$ collision radius"),
            Line2D([], [], color="#555555", linestyle="--", linewidth=1.0,
                   label=r"$D_C$ safety radius"),
        ]
    if show_cones:
        handles += [
            Patch(facecolor=STYLE["fov_color"], alpha=0.3, edgecolor="none", label="field of view"),
            Patch(facecolor=STYLE["blind_color"], alpha=0.3, hatch="xx",
                  edgecolor=STYLE["blind_color"], label="blindspot"),
        ]
    return handles


# ---------------------------------------------------------------------------
# Top-level renders
# ---------------------------------------------------------------------------


def render_arena_backdrop(
    scene: Scene,
    out_dir: str | os.PathLike = "figures",
    dpi: int = 300,
    pixels: int = 2400,
) -> Path:
    """Arena-only backdrop whose pixel extent is exactly ``[0, arena]^2``."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    arena = scene.arena_size

    fig = plt.figure(figsize=(pixels / dpi, pixels / dpi), dpi=dpi)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0.0, arena)
    ax.set_ylim(0.0, arena)
    ax.set_aspect("equal")
    ax.axis("off")

    draw_hazard_field(ax, arena)
    for area in scene.road_areas:
        draw_road_area(ax, area, scene)
    for highway in scene.highways:
        draw_highway(ax, highway, scene)
    if C.SHOW_JUNCTIONS:
        draw_junctions(ax, scene)
    draw_workstations(ax, scene)

    path = out_path / "scene_arena.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def render_scene(
    scene: Scene,
    out_dir: str | os.PathLike = "figures",
    show_cones: bool = True,
    show_keepout: bool = True,
    dpi: int = 300,
) -> list[Path]:
    """Render the scene to PNG + PDF and return the written paths."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    arena_png = render_arena_backdrop(scene, out_path, dpi=dpi)

    fig, ax = plt.subplots(figsize=(11, 10))
    arena = scene.arena_size

    draw_hazard_field(ax, arena)
    for area in scene.road_areas:
        draw_road_area(ax, area, scene)
    for highway in scene.highways:
        draw_highway(ax, highway, scene)
    if C.SHOW_JUNCTIONS:
        draw_junctions(ax, scene)

    if show_cones:
        layout = scene.resolved_layout
        for agent in scene.agents:
            draw_fov_cone(ax, agent, layout.fov_range)
            draw_blindspot(ax, agent, layout.blind_range)
            draw_occluders(ax, agent)

    draw_workstations(ax, scene)
    scale = body_scale(scene)
    for agent in scene.agents:
        draw_agent(ax, agent, scale=scale, show_keepout=show_keepout)
    draw_robot_goal(ax, scene, show_keepout=show_keepout)

    ax.set_xlim(0, arena)
    ax.set_ylim(0, arena)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    n_shared = sum(h.access == C.SHARED for h in scene.highways)
    ax.set_title(
        "Construction-site social navigation environment (graph-structured)\n"
        f"seed={scene.seed}   M={len(scene.agents)} "
        f"({scene.num_humans} humans, {scene.num_vehicles} vehicles)   "
        f"{len(scene.nodes)} nodes / {len(scene.highways)} highways "
        f"({n_shared} shared)",
        fontsize=12,
    )
    ax.set_axisbelow(True)
    ax.legend(
        handles=_legend_handles(show_cones, show_keepout),
        loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True, fontsize=8.5,
    )

    png = out_path / "scene.png"
    pdf = out_path / "scene.pdf"
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf, arena_png]

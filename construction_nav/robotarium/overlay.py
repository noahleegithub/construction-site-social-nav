"""Top-down worksite overlay for the Robotarium's projected arena figure.

The Robotarium scales the simulator's figure window to the testbed and projects
it onto the arena floor, so anything drawn inside the arena boundaries appears
on the floor. This module draws the construction site -- corridors, junctions,
workstations, the planned route, the robot's start, and its goal -- into the
simulator's existing axes.

Two deliberate constraints:

* Matplotlib is imported lazily and this module never calls
  ``matplotlib.use(...)``. :mod:`construction_nav.render` switches to ``Agg`` at
  import time, which would replace the GUI backend the projector needs, so it is
  not used here.
* Only 2D artists are used. The portal's 3D toolkit (``mpl_toolkits.mplot3d``)
  may be unavailable (the log warns about it), and the simulator visualization
  is 2D anyway.
"""

from __future__ import annotations

import numpy as np

from construction_nav.graph import route_points

#: Same palette as :data:`construction_nav.render.STYLE`, copied so the hardware
#: bundle does not pull in the Agg-only renderer.
_COLORS = {
    "human": "#1f6feb",
    "vehicle": "#d2762b",
    "highway_face": "#dfe6ea",
    "highway_edge": "#90a4ae",
    "junction": "#37474f",
    "route": "#f1c40f",
    "robot": "#27ae60",
    "goal": "#f1c40f",
    "footprint": "0.55",
}


def _corridor_quad(p_u: np.ndarray, p_v: np.ndarray, width: float) -> np.ndarray:
    """Corners of a constant-width corridor between two points."""
    direction = p_v - p_u
    length = float(np.linalg.norm(direction))
    normal = np.array([-direction[1], direction[0]]) / max(length, 1e-9)
    half = normal * (width / 2.0)
    return np.array([p_u + half, p_v + half, p_v - half, p_u - half])


def draw_site_overlay(ax, transform, scene) -> None:
    """Draw ``scene`` into a Robotarium axes in Robotarium coordinates.

    ``ax`` is the simulator's axes handle, ``transform`` is a
    :class:`~construction_nav.robotarium.arena.RobotariumTransform`, and ``scene``
    is the construction site. The axes limits are restored afterwards so adding
    the overlay does not rescale the projected view.
    """
    import matplotlib.patches as mpatches

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    to_robotarium = transform.to_robotarium
    scale = transform.scale
    positions = scene.positions()
    labelled = 0

    # Site footprint: the part of the arena the miniature worksite occupies.
    half = scene.arena_size / 2.0 * scale
    ax.add_patch(
        mpatches.Rectangle(
            (-half, -half),
            2.0 * half,
            2.0 * half,
            fill=False,
            linestyle=":",
            edgecolor=_COLORS["footprint"],
            linewidth=0.8,
            zorder=0.4,
            clip_on=True,
        )
    )

    # Explicit off-road shading from the same map the simulation uses.
    road_map = getattr(scene, "road_map", None)
    if road_map is not None and road_map.has_geometry:
        raster = road_map.raster(96)
        off_road = np.ma.masked_where(raster >= 0.0, np.ones_like(raster))
        ax.imshow(
            off_road,
            extent=(-half, half, -half, half),
            origin="lower",
            cmap="Reds",
            alpha=0.25,
            interpolation="nearest",
            zorder=0.05,
            clip_on=True,
        )

    for highway in scene.highways:
        p_u, p_v = to_robotarium(positions[[highway.u, highway.v]])
        ax.add_patch(
            mpatches.Polygon(
                _corridor_quad(p_u, p_v, highway.width * scale),
                closed=True,
                facecolor=_COLORS["highway_face"],
                edgecolor=_COLORS["highway_edge"],
                linewidth=0.5,
                alpha=0.85,
                zorder=0.6,
                clip_on=True,
            )
        )

    junctions = to_robotarium(
        np.array([n.pos for n in scene.nodes if n.role == "junction"])
    )
    if len(junctions):
        ax.plot(
            junctions[:, 0],
            junctions[:, 1],
            linestyle="none",
            marker="o",
            markersize=3,
            color=_COLORS["junction"],
            zorder=0.8,
        )

    for kind, label in (
        ("human", "human workstation"),
        ("vehicle", "vehicle workstation"),
    ):
        stations = to_robotarium(
            np.array(
                [
                    n.pos
                    for n in scene.nodes
                    if n.role == "workstation" and n.kind == kind
                ]
            )
        )
        if len(stations):
            ax.plot(
                stations[:, 0],
                stations[:, 1],
                linestyle="none",
                marker="s",
                markersize=6,
                markerfacecolor=_COLORS[kind],
                markeredgecolor="black",
                markeredgewidth=0.4,
                label=label,
                zorder=0.9,
            )
            labelled += 1

    route = route_points(scene, scene.planned_route)
    if len(route) >= 2:
        projected = to_robotarium(route)
        ax.plot(
            projected[:, 0],
            projected[:, 1],
            linestyle=(0, (4, 3)),
            linewidth=1.4,
            color=_COLORS["route"],
            label="planned route",
            zorder=1.0,
        )
        labelled += 1

    start = to_robotarium(scene.robot_pos[None, :])[0]
    ax.plot(
        start[0],
        start[1],
        linestyle="none",
        marker="o",
        markersize=6,
        markerfacecolor=_COLORS["robot"],
        markeredgecolor="black",
        markeredgewidth=0.5,
        label="robot start",
        zorder=1.1,
    )
    goal = to_robotarium(scene.final_goal_pos[None, :])[0]
    ax.plot(
        goal[0],
        goal[1],
        linestyle="none",
        marker="*",
        markersize=15,
        markerfacecolor=_COLORS["goal"],
        markeredgecolor="black",
        markeredgewidth=0.5,
        label="goal",
        zorder=1.2,
    )
    labelled += 2

    if labelled:
        ax.legend(
            loc="upper left",
            fontsize=5,
            framealpha=0.75,
            borderpad=0.3,
            handlelength=1.2,
        )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

"""Floor overlay: static site, live sensing geometry, no legend."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pytest

from construction_nav.env import ConstructionEnv
from construction_nav.robotarium.arena import RobotariumTransform, robotarium_scene
from construction_nav.robotarium.overlay import draw_floor_overlay, draw_site_overlay


def test_floor_overlay_has_no_legend_and_draws_workstations():
    scene = robotarium_scene(seed=10, num_agents=5)
    fig, ax = plt.subplots()
    draw_site_overlay(ax, RobotariumTransform(scene.arena_size), scene)
    assert ax.get_legend() is None
    # One marker per workstation, drawn as a square.
    squares = [
        line for line in ax.lines
        if line.get_marker() == "s"
    ]
    n_stations = sum(
        1 for node in scene.nodes if node.role == "workstation"
    )
    assert len(squares) == 2  # one collection per kind
    assert n_stations >= 2
    plt.close(fig)


def test_sensing_overlay_tracks_the_live_state():
    scene = robotarium_scene(seed=10, num_agents=5)
    env = ConstructionEnv(scene, dt=0.5)
    transform = RobotariumTransform(scene.arena_size)
    fig, ax = plt.subplots()
    updater = draw_floor_overlay(ax, transform, scene)
    assert callable(updater)
    assert ax.get_legend() is None

    wedges = [p for p in ax.patches if isinstance(p, mpatches.Wedge)]
    circles = [p for p in ax.patches if isinstance(p, mpatches.Circle)]
    assert len(wedges) >= 2 * len(scene.agents)   # FOV + blind per agent
    assert len(circles) == 2                      # robot D_S + D_C

    # Move the robot and one agent, then refresh the projection.
    env.robot.pos = env.robot.pos + np.array([0.1, -0.05])
    env.scene.agents[0].pos = env.scene.agents[0].pos + np.array([0.05, 0.02])
    updater(env)

    expected = transform.to_robotarium(env.robot.pos[None, :])[0]
    ds, dc = circles
    assert np.allclose(ds.center, expected, atol=1e-9)
    assert np.allclose(dc.center, expected, atol=1e-9)
    assert ds.radius == pytest.approx(env.robot.D_S * transform.scale)
    assert dc.radius == pytest.approx(env.robot.D_C * transform.scale)

    agent_expected = transform.to_robotarium(env.scene.agents[0].pos[None, :])[0]
    assert np.allclose(wedges[0].center, agent_expected, atol=1e-9)
    plt.close(fig)

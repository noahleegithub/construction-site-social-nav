"""Road / off-road geometry and the off-road cost term."""

from __future__ import annotations

import numpy as np
import pytest

from construction_nav import config as C
from construction_nav import metrics
from construction_nav.env import ConstructionEnv, generate_scene
from construction_nav.map import RoadMap


def test_generated_scene_has_road_and_off_road():
    scene = generate_scene(seed=0, num_agents=5)
    road_map = scene.road_map
    assert isinstance(road_map, RoadMap)
    assert road_map.has_geometry

    route = np.array([scene.nodes[i].pos for i in scene.planned_route])
    assert np.all(road_map.road_margin(route) > 0.0)

    grid = road_map.raster(48)
    assert np.any(grid > 0.0)      # corridors
    assert np.any(grid < 0.0)      # off-road corners


def test_map_patch_shape_and_orientation():
    scene = generate_scene(seed=0, num_agents=5)
    context = C.MAP_CONTEXT_FRAC * scene.arena_size
    patch = scene.road_map.patch(
        scene.robot_pos, scene.robot_heading, context, C.MAP_PATCH
    )
    assert patch.shape == (C.MAP_PATCH, C.MAP_PATCH)
    assert np.isfinite(patch).all()
    assert patch.min() >= -1.0 and patch.max() <= 1.0
    assert patch.max() > 0.0       # the robot starts on the road


def test_offroad_integral_zero_on_route_and_positive_off_it():
    scene = generate_scene(seed=0, num_agents=5)
    env = ConstructionEnv(scene)
    for _ in range(5):
        info = env.step()
    assert info.offroad_integral == pytest.approx(0.0)
    assert info.offroad_time == pytest.approx(0.0)

    grid = scene.road_map.raster(32)
    # A corner of the arena is off-road for this generated site.
    env.robot.pos = np.array([0.01 * scene.arena_size, 0.01 * scene.arena_size])
    info = env.log_step(robot_speed=0.0)
    assert info.offroad_integral > 0.0
    assert info.offroad_time > 0.0


def test_navigation_cost_includes_offroad_term():
    base = metrics.navigation_cost(10.0, 2.0, 1.0)
    with_offroad = metrics.navigation_cost(
        10.0, 2.0, 1.0, offroad_time=3.0, lambda_offroad=2.0
    )
    assert with_offroad == pytest.approx(base + 6.0)


def test_navigation_cost_blind_credit_is_smaller_than_penalty():
    blind = metrics.navigation_cost(10.0, 0.0, 0.0, blind_time=4.0)
    seen = metrics.navigation_cost(10.0, 0.0, 0.0, seen_time=4.0)
    assert blind == pytest.approx(14.0)
    assert seen == pytest.approx(10.0 - 0.25 * 4.0)
    assert blind > 10.0 > seen


def test_summarize_trial_reports_offroad_terms():
    scene = generate_scene(seed=0, num_agents=5)
    env = ConstructionEnv(scene)
    for _ in range(5):
        env.step()
    summary = metrics.summarize_trial(env)
    assert "offroad_integral" in summary
    assert "offroad_time" in summary
    assert summary["offroad_integral"] == pytest.approx(env.offroad_integral)

"""Directional BEV visibility profiles and the radial distribution function."""

from __future__ import annotations

import numpy as np
import pytest

from construction_nav import config as C
from construction_nav.env import ConstructionEnv, generate_scene
from construction_nav.perception import (
    default_profile,
    rdf_counts,
    rdf_from_counts,
    sample_profile,
)


def _layout(arena: float):
    return C.Layout.for_arena(arena)


def test_sampled_profiles_are_bounded_and_heterogeneous():
    layout = _layout(60.0)
    rng = np.random.default_rng(0)
    profiles = [
        sample_profile(rng, "human", False, layout),
        sample_profile(rng, "human", True, layout),
        sample_profile(rng, "vehicle", False, layout),
    ]
    assert [p.carrying for p in profiles] == [False, True, False]
    assert 0.35 <= profiles[1].attentiveness <= 0.9
    assert profiles[2].blind_half_angle > profiles[0].blind_half_angle
    assert profiles[1].r_blind_occluded > profiles[0].r_blind_occluded
    for p in profiles:
        assert 0.0 < p.attentiveness <= 1.0
        assert p.a_blind < 1.0
        assert p.blind_range >= p.r_blind_occluded


def test_visibility_is_zero_behind_a_carrier():
    layout = _layout(60.0)
    profile = sample_profile(np.random.default_rng(4), "human", True, layout)
    # Well inside the occluded cutoff, directly behind.
    assert profile.visibility(2.4, np.pi) == pytest.approx(0.0, abs=1e-9)
    # Same range in front is visible.
    assert profile.visibility(2.4, 0.0) > 0.0
    # Never negative, never above one.
    for r in np.linspace(0.0, 12.0, 25):
        for th in np.linspace(-np.pi, np.pi, 25):
            assert 0.0 <= profile.visibility(r, th) <= 1.0


def test_profiles_scale_with_arena():
    a = sample_profile(np.random.default_rng(7), "vehicle", False, _layout(60.0))
    b = sample_profile(np.random.default_rng(7), "vehicle", False, _layout(3.0))
    assert b.r_blind_open == pytest.approx(a.r_blind_open * 0.05)
    assert b.r_blind_occluded == pytest.approx(a.r_blind_occluded * 0.05)
    assert b.body_radius == pytest.approx(a.body_radius * 0.05)
    assert b.blind_half_angle == pytest.approx(a.blind_half_angle)


def test_scene_agents_have_profiles_and_only_humans_carry():
    scene = generate_scene(seed=0, num_agents=19)
    for agent in scene.agents:
        assert agent.profile is not None
        assert agent.profile.kind == agent.kind
        if agent.kind == "vehicle":
            assert not agent.carrying


def test_rdf_area_normalisation_and_inverse_r_envelope():
    layout = _layout(60.0)
    profile = default_profile("human", layout)
    ego = np.array([0.0, 0.0])
    # A dense uniform disk of points.
    rng = np.random.default_rng(0)
    r = 6.0 * np.sqrt(rng.random(4000))
    th = rng.uniform(-np.pi, np.pi, 4000)
    pts = np.stack([r * np.cos(th), r * np.sin(th)], axis=1)
    counts, vis = rdf_counts(ego, 0.0, pts, profile, r_max=6.0, n_r=12, n_theta=12)
    assert counts.sum() == pytest.approx(4000)
    rho0 = 4000 / (np.pi * 6.0**2)
    g_agent, g_sensor = rdf_from_counts(counts, vis, 6.0, rho0)
    assert g_agent.shape == (12, 12)
    # On a uniform sample the occupancy is flat, while the sensor envelope
    # falls with radius because of the 1/r factor.
    inner = float(np.mean(g_sensor[1:4]))
    outer = float(np.mean(g_sensor[8:11]))
    assert inner > outer


def test_environment_visibility_and_blindspot_metrics():
    env = ConstructionEnv(generate_scene(seed=0, num_agents=7))
    obs = env.observe()
    assert obs.visibility is not None
    assert obs.visibility.shape[1] == 10
    for _ in range(30):
        env.step()
    assert env.blindspot_time >= 0.0
    assert env.blindspot_integral >= 0.0


def test_vehicle_hood_is_a_front_occluder():
    layout = _layout(60.0)
    profile = sample_profile(np.random.default_rng(12), "vehicle", False, layout)
    sector = profile.occluders[0]
    r = 0.5 * (sector.r_min + sector.r_max)
    assert profile.visibility(r, sector.center_angle) < 0.25
    # Off to the side of the bonnet and beyond its range, visibility recovers.
    assert profile.visibility(r, 1.2) > profile.visibility(r, sector.center_angle)
    assert profile.visibility(sector.r_max + 1.0, sector.center_angle) > 0.5


def test_carried_load_blocks_inside_the_forward_fov():
    layout = _layout(60.0)
    profile = sample_profile(np.random.default_rng(13), "human", True, layout)
    sector = profile.occluders[0]
    r = max(0.8 * sector.r_max, profile.r_blind_open + 0.4)
    # The load sector is inside the nominal forward FOV but still occludes.
    assert abs(sector.center_angle) < profile.fov_half_angle
    assert profile.visibility(r, sector.center_angle) < profile.visibility(r, -1.0)
    from construction_nav.perception import in_occluder
    assert in_occluder(profile, r, sector.center_angle)
    assert not in_occluder(profile, sector.r_max + 1.0, sector.center_angle)


def test_forward_fov_is_per_kind_and_scale_invariant():
    human = default_profile("human", _layout(60.0))
    vehicle = default_profile("vehicle", _layout(60.0))
    assert vehicle.fov_range > human.fov_range
    assert vehicle.fov_range >= 6.0
    assert human.fov_range >= 3.5
    # Same seed at two arena sizes: range scales, angle does not.
    a = sample_profile(np.random.default_rng(21), "vehicle", False, _layout(60.0))
    b = sample_profile(np.random.default_rng(21), "vehicle", False, _layout(3.0))
    assert b.fov_range == pytest.approx(a.fov_range * 0.05)
    assert b.fov_half_angle == pytest.approx(a.fov_half_angle)


def test_visibility_uses_the_sampled_fov_range():
    layout = _layout(60.0)
    vehicle = default_profile("vehicle", layout)
    human = default_profile("human", layout)
    # A point 8 m directly ahead of the vehicle is inside its sampled FOV but
    # far outside the human's range.
    assert vehicle.visibility(8.0, 0.0) > 0.0
    assert human.visibility(8.0, 0.0) == pytest.approx(0.0, abs=1e-6)

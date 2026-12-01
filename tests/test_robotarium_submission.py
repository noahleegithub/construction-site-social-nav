"""Hardware submission entry point: settings, planner choices, and outputs."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pytest

from construction_nav.planner import FixedRadiusPlanner, OrcaPlanner
from construction_nav.robotarium import submission
from construction_nav.robotarium.arena import (
    BOUNDARIES,
    RobotariumTransform,
    robotarium_scene,
)
from construction_nav.robotarium.bridge import (
    _construct_robotarium,
    _draw_overlay,
    _report_errors,
)
from construction_nav.robotarium.overlay import draw_site_overlay

ROOT = Path(__file__).resolve().parents[1]


def _builder():
    path = ROOT / "scripts" / "build_robotarium_submission.py"
    spec = importlib.util.spec_from_file_location("build_robotarium_submission", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _result():
    return SimpleNamespace(
        reached_goal=True,
        t=12.5,
        dt=0.033,
        plan_dt=0.5,
        loop_steps=7,
        steps=8,
        n_collision_steps=0,
        robotarium_poses=np.zeros((3, 6, 8)),
        site_trajectories=np.zeros((6, 8, 2)),
        validation={
            "robots_too_close": 0,
            "robots_outside_boundaries": 0,
            "exceeded_actuator_limits": 0,
        },
    )


def test_main_uses_hardware_safe_settings(monkeypatch, tmp_path):
    scene = SimpleNamespace(arena_size=3.0)
    seen: dict = {}

    def fake_scene(**kwargs):
        seen["scene_kwargs"] = kwargs
        return scene

    def fake_trial(scene_arg, **kwargs):
        seen["scene"] = scene_arg
        seen["trial_kwargs"] = kwargs
        return _result()

    monkeypatch.setattr(submission, "robotarium_scene", fake_scene)
    monkeypatch.setattr(submission, "run_robotarium_trial", fake_trial)

    assert submission.main(tmp_path) == 0

    assert seen["scene"] is scene
    assert seen["scene_kwargs"] == {
        "seed": submission.SEED,
        "num_agents": submission.NUM_AGENTS,
    }
    kwargs = seen["trial_kwargs"]
    assert kwargs["skip_initialization"] is False
    assert kwargs["barrier_mode"] == "all"
    assert kwargs["show_figure"] is True
    assert kwargs["overlay"] is submission.draw_floor_overlay
    assert kwargs["report_errors"] is True
    assert kwargs["max_steps"] == submission.MAX_STEPS
    assert isinstance(kwargs["planner"], FixedRadiusPlanner)

    summary = np.load(tmp_path / "robotarium_result.npy")
    assert summary.shape == (1,)
    row = summary[0]
    assert row["seed"] == submission.SEED
    assert row["num_agents"] == submission.NUM_AGENTS
    assert row["duration_s"] == submission.DURATION_SECONDS
    assert bool(row["reached_goal"]) is True
    assert row["robots_too_close"] == 0
    assert row["robots_outside_boundaries"] == 0
    assert row["exceeded_actuator_limits"] == 0

    assert np.load(tmp_path / "robotarium_poses.npy").shape == (3, 6, 8)
    assert np.load(tmp_path / "site_trajectories.npy").shape == (6, 8, 2)


def test_builder_emits_one_self_contained_python_file(tmp_path):
    builder = _builder()
    artifact = builder.build(tmp_path)

    assert artifact == tmp_path / "robotarium_submission.py"
    assert artifact.is_file()
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "robotarium_submission.py"
    ]

    source = artifact.read_text(encoding="utf-8")
    compile(source, str(artifact), "exec")
    assert "_MODULES = {" in source
    assert "from construction_nav.robotarium.submission import main" in source

    modules = builder.discover_modules()
    order = builder.module_order(modules)
    assert builder.ENTRY in modules
    assert "construction_nav.predict" in modules
    assert "construction_nav.predict.constant_velocity" in modules
    assert "construction_nav.robotarium.overlay" in modules
    # The learned predictors and the Agg-only renderer are not part of this run.
    assert "construction_nav.predict.diffusion" not in modules
    assert "construction_nav.predict.nets" not in modules
    assert "construction_nav.render" not in modules

    assert order.index("construction_nav.env") < order.index(
        "construction_nav.planner.fixed_radius"
    )
    assert order.index("construction_nav.planner") < order.index(builder.ENTRY)


def test_build_planner_choices():
    assert isinstance(submission.build_planner("fixed-radius"), FixedRadiusPlanner)
    assert isinstance(submission.build_planner("orca"), OrcaPlanner)
    assert submission.build_planner("path-following") is None


def test_build_planner_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown planner"):
        submission.build_planner("mpc")


def test_report_errors_prefers_debug_and_supports_legacy_api():
    calls: list[str] = []

    class Current:
        def debug(self):
            calls.append("debug")

    class Legacy:
        def call_at_scripts_end(self):
            calls.append("legacy")

    _report_errors(Current())
    _report_errors(Legacy())
    assert calls == ["debug", "legacy"]


def test_construct_robotarium_falls_back_to_headless():
    calls = []

    class FakeRobotarium:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            if kwargs["show_figure"]:
                raise RuntimeError("no display")

    with pytest.warns(RuntimeWarning, match="figure unavailable"):
        robotarium = _construct_robotarium(
            FakeRobotarium, {"show_figure": True, "number_of_robots": 6}
        )

    assert isinstance(robotarium, FakeRobotarium)
    assert [call["show_figure"] for call in calls] == [True, False]
    assert calls[1]["number_of_robots"] == 6


def test_construct_robotarium_does_not_hide_headless_failures():
    class Broken:
        def __init__(self, **kwargs):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _construct_robotarium(Broken, {"show_figure": False})


def test_overlay_draws_site_and_preserves_limits():
    scene = robotarium_scene(seed=11, num_agents=5)
    transform = RobotariumTransform(scene.arena_size)
    fig, ax = plt.subplots()
    ax.set_xlim(BOUNDARIES[0] - 0.05, BOUNDARIES[1] + 0.05)
    ax.set_ylim(BOUNDARIES[2] - 0.05, BOUNDARIES[3] + 0.05)
    before = (ax.get_xlim(), ax.get_ylim())

    draw_site_overlay(ax, transform, scene)

    assert ax.patches
    assert (ax.get_xlim(), ax.get_ylim()) == before
    plt.close(fig)


def test_overlay_failure_is_warned_not_raised():
    class FakeRps:
        _axes_handle = object()

    def broken(axes, transform, scene):
        raise RuntimeError("bad backend")

    with pytest.warns(RuntimeWarning, match="overlay could not be drawn"):
        _draw_overlay(FakeRps(), broken, None, None)


def test_overlay_is_skipped_without_a_figure():
    class HeadlessRps:
        _axes_handle = None

    def should_not_run(axes, transform, scene):
        pytest.fail("overlay should be skipped without a figure")

    _draw_overlay(HeadlessRps(), should_not_run, None, None)

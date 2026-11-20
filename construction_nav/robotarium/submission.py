"""Unattended entry point for a Robotarium hardware submission.

This module is deliberately small and free of command-line parsing and
project-relative file dependencies. The hardware portal runs the script without
a user present, so it builds the same miniature scene used by the local demos,
runs the fixed-radius baseline on the Robotarium API, writes the result to the
working directory, and prints a JSON summary to the experiment log.

The simulator's figure is what the Robotarium scales to the testbed and projects
onto the arena floor, so the run enables it and draws the construction site into
it. If the portal cannot create a figure, the bridge falls back to a headless run
so the experiment data is still produced.

The default target is the ``social_navigation`` seed shipped in
``figures/robotarium_demo.json`` (seed 11, five agents). The portal accepts
individual files only; ``scripts/build_robotarium_submission.py`` inlines this
module and its dependencies into one self-contained ``.py`` for upload.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from construction_nav.planner import FixedRadiusPlanner, OrcaPlanner
from construction_nav.robotarium.arena import robotarium_scene
from construction_nav.robotarium.bridge import run_robotarium_trial
from construction_nav.robotarium.overlay import draw_site_overlay

#: Shipped demo case: the first entry in ``figures/robotarium_demo.json``.
CASE = "social_navigation"
SEED = 11
NUM_AGENTS = 5
MAX_STEPS = 2500
PLANNER = "fixed-radius"

#: The portal projects the simulator's figure onto the arena floor. Keep it on
#: for hardware runs; the bridge drops it automatically if the display fails.
SHOW_FIGURE = True

#: Suggested value for the experiment form's estimated-duration field.
DURATION_SECONDS = 120

#: The portal only accepts a fixed set of upload/output extensions; ``.npy`` is
#: on that list, so the result summary is stored as a structured array rather
#: than JSON.
SUMMARY_DTYPE = np.dtype(
    [
        ("seed", "i4"),
        ("num_agents", "i4"),
        ("arena", "f8"),
        ("duration_s", "i4"),
        ("reached_goal", "?"),
        ("t", "f8"),
        ("steps", "i4"),
        ("n_collision_steps", "i4"),
        ("robots_too_close", "i4"),
        ("robots_outside_boundaries", "i4"),
        ("exceeded_actuator_limits", "i4"),
    ]
)


def build_planner(name: str):
    """Return the planner for ``name``, or ``None`` for path following."""
    if name == "fixed-radius":
        return FixedRadiusPlanner(use_oracle=False)
    if name == "orca":
        return OrcaPlanner()
    if name == "path-following":
        return None
    raise ValueError(
        f"unknown planner {name!r}; expected 'fixed-radius', 'orca', or "
        "'path-following'"
    )


def main(out_dir: str | Path = ".") -> int:
    """Run the hardware experiment and write its results to ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    scene = robotarium_scene(seed=SEED, num_agents=NUM_AGENTS)
    result = run_robotarium_trial(
        scene,
        planner=build_planner(PLANNER),
        max_steps=MAX_STEPS,
        show_figure=SHOW_FIGURE,
        sim_in_real_time=True,
        barrier_mode="all",
        skip_initialization=False,
        report_errors=True,
        overlay=draw_site_overlay,
    )

    validation = {key: int(value) for key, value in result.validation.items()}
    summary = {
        "case": CASE,
        "seed": SEED,
        "num_agents": NUM_AGENTS,
        "arena": float(scene.arena_size),
        "planner": PLANNER,
        "duration_s": DURATION_SECONDS,
        "reached_goal": bool(result.reached_goal),
        "t": float(result.t),
        "steps": int(result.steps),
        "n_collision_steps": int(result.n_collision_steps),
        "validation": validation,
    }

    row = np.array(
        [
            (
                SEED,
                NUM_AGENTS,
                float(scene.arena_size),
                DURATION_SECONDS,
                bool(result.reached_goal),
                float(result.t),
                int(result.steps),
                int(result.n_collision_steps),
                validation.get("robots_too_close", 0),
                validation.get("robots_outside_boundaries", 0),
                validation.get("exceeded_actuator_limits", 0),
            )
        ],
        dtype=SUMMARY_DTYPE,
    )
    np.save(out / "robotarium_result.npy", row)
    np.save(out / "robotarium_poses.npy", result.robotarium_poses)
    np.save(out / "site_trajectories.npy", result.site_trajectories)

    # The portal copies stdout into the experiment log, so keep the summary
    # machine-readable as well as human-readable.
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

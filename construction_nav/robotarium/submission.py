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

from construction_nav import config as C
from construction_nav.numpy_infer import from_blob
from construction_nav.planner import FixedRadiusPlanner, JointPlanner, OrcaPlanner
from construction_nav.robotarium.arena import robotarium_scene
from construction_nav.robotarium.bridge import run_robotarium_trial
from construction_nav.robotarium.overlay import draw_floor_overlay

#: Shipped demo case: the ``social_navigation`` scene.
CASE = "social_navigation"
#: Seed 15 has a close human/vehicle encounter and all three submitted planners
#: reach both goals through the platform initialization path with zero
#: proximity/boundary/actuator violations. (Seed 11 is a free run; seed 10 hangs
#: in initialization; seed 13 deadlocks the diffusion planner there.)
SEED = 15
NUM_AGENTS = 5
#: The bridge now runs the robot's whole itinerary (both goals), so the cap has
#: to cover two legs rather than one. One leg takes 1300-2200 steps at the
#: Robotarium timestep; 6000 leaves headroom and is still under ~3.5 minutes.
MAX_STEPS = 6000
PLANNER = "fixed-radius"

#: Base64 ``npz`` blob for the learned planners. The build script replaces this
#: empty string with the weights of the requested model, so the uploaded file
#: needs neither PyTorch nor a side-car checkpoint.
WEIGHTS_B64 = ""

#: Estimated wall-clock duration per experiment, for the portal form.
DURATION_BY_PLANNER = {
    "fixed-radius": 240,
    "orca": 240,
    "oracle": 240,
    "diffusion": 240,
    "trajectron": 240,
}

#: The portal projects the simulator's figure onto the arena floor. Keep it on
#: for hardware runs; the bridge drops it automatically if the display fails.
SHOW_FIGURE = True

#: Suggested value for the experiment form's estimated-duration field.
DURATION_SECONDS = 240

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
    if name == "oracle":
        return JointPlanner(oracle=True, plan_dt=C.DT)
    if name in {"diffusion", "trajectron"}:
        if not WEIGHTS_B64:
            raise ValueError(f"{name} needs an embedded weights blob")
        predictor = from_blob(WEIGHTS_B64)
        # The diffusion sampler is stochastic; pin it to the experiment seed so a
        # submission is reproducible and matches the validated run.
        if hasattr(predictor, "reseed"):
            predictor.reseed(SEED)
        return JointPlanner(predictor=predictor, plan_dt=C.DT)
    if name == "path-following":
        return None
    raise ValueError(
        f"unknown planner {name!r}; expected 'fixed-radius', 'orca', "
        "'oracle', 'diffusion', 'trajectron', or 'path-following'"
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
        overlay=draw_floor_overlay,
    )

    validation = {key: int(value) for key, value in result.validation.items()}
    duration = int(DURATION_BY_PLANNER.get(PLANNER, DURATION_SECONDS))
    summary = {
        "case": CASE,
        "seed": SEED,
        "num_agents": NUM_AGENTS,
        "arena": float(scene.arena_size),
        "planner": PLANNER,
        "duration_s": duration,
        "reached_goal": bool(result.reached_goal),
        "t": float(result.t),
        "dt": float(result.dt),
        "plan_dt": float(result.plan_dt),
        "steps": int(result.steps),
        "loop_steps": int(result.loop_steps),
        "n_collision_steps": int(result.n_collision_steps),
        "validation": validation,
    }

    row = np.array(
        [
            (
                SEED,
                NUM_AGENTS,
                float(scene.arena_size),
                duration,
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

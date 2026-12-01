#!/usr/bin/env python
"""Site-frame videos and Robotarium validation for the learned planners.

    python scripts/robotarium_methods.py --methods diffusion trajectron oracle

For each method this writes a miniature-site animation
(``figures/demo_social_navigation_<method>.{gif,png,pdf}``) using the same
torch-free policy that is submitted to the Robotarium, and runs the Robotarium
bridge once to record the platform's ``debug()`` validation counters. The
planners decide at the site cadence (``C.DT``) while the bridge integrates at the
platform timestep, so the submitted scripts and these videos follow the same
policy.

The site metrics and the platform validation are both written to
``figures/robotarium_methods.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from construction_nav import config as C
from construction_nav.metrics import navigation_cost
from construction_nav.numpy_infer import from_checkpoint
from construction_nav.planner import JointPlanner
from construction_nav.render_anim import animate_trial
from construction_nav.render_trials import plot_trial
from construction_nav.robotarium.arena import robotarium_scene
from construction_nav.robotarium.bridge import run_robotarium_trial
from construction_nav.robotarium.submission import SEED


def build_planner(method: str):
    if method == "oracle":
        return JointPlanner(oracle=True, plan_dt=C.DT)
    predictor = from_checkpoint(f"checkpoints/{method}.pt")
    return JointPlanner(predictor=predictor, plan_dt=C.DT)


def _reseed(planner, seed: int) -> None:
    predictor = getattr(planner, "predictor", None)
    if predictor is not None and hasattr(predictor, "reseed"):
        predictor.reseed(seed)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--methods", nargs="+", default=["diffusion", "trajectron", "oracle"])
    parser.add_argument("--agents", type=int, default=5)
    # Default to the shipped hardware seed so a bare invocation reproduces the
    # submitted experiments rather than the free-run demo seed.
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-steps", type=int, default=6000)
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    parser.add_argument("--no-animate", action="store_true")
    parser.add_argument("--no-validate", action="store_true")
    parser.add_argument("--json", type=Path, default=Path("figures/robotarium_methods.json"))
    args = parser.parse_args()

    out: dict[str, dict] = {}
    for method in args.methods:
        started = time.time()
        print(f"\n=== {method} ===")
        planner = build_planner(method)

        # Site-frame video (correct 0.5 s cadence, same policy as the submission).
        scene = robotarium_scene(seed=args.seed, num_agents=args.agents)
        _reseed(planner, args.seed)
        paths, summary = plot_trial(
            scene, args.out_dir,
            name=f"demo_social_navigation_{method}",
            planner=planner, steps=4000,
        )
        if not args.no_animate:
            _reseed(planner, args.seed)
            paths += animate_trial(
                scene, args.out_dir,
                name=f"demo_social_navigation_{method}",
                planner=planner, steps=args.max_steps, max_frames=600,
                fps=10, dpi=90,
            )

        J = navigation_cost(
            summary["travel_time"],
            summary["safety_time"],
            summary["freeze_time"],
            offroad_time=summary["offroad_time"],
            blind_time=summary["blindspot_time"],
            seen_time=summary["seen_time"],
        )
        site = {**summary, "J": J}

        record = {
            "seed": int(args.seed),
            "agents": int(args.agents),
            "site": site,
            "figures": [str(p) for p in paths],
        }
        if not args.no_validate:
            _reseed(planner, args.seed)
            result = run_robotarium_trial(
                robotarium_scene(seed=args.seed, num_agents=args.agents),
                planner=planner, max_steps=args.max_steps, plan_dt=C.DT,
                barrier_mode="all",
            )
            record["robotarium"] = {
                "reached": bool(result.reached_goal),
                "t": float(result.t),
                "dt": float(result.dt),
                "plan_dt": float(result.plan_dt),
                "steps": int(result.steps),
                "loop_steps": int(result.loop_steps),
                "n_collision_steps": int(result.n_collision_steps),
                "validation": {k: int(v) for k, v in result.validation.items()},
            }
        record["wall_time_s"] = round(time.time() - started, 1)
        out[method] = record
        print(
            f"{method}: site J {J:.1f}  travel {site['travel_time']:.1f}s  "
            f"contacts {site['n_collision_events']}  "
            + (
                f"robotarium {record['robotarium']['validation']} "
                f"steps {record['robotarium']['steps']}"
                if "robotarium" in record else "no validation"
            )
        )

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()

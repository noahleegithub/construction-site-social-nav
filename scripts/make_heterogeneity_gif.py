#!/usr/bin/env python
"""Render a GIF of the heterogeneous, time-varying agent simulation.

    python scripts/make_heterogeneity_gif.py --agents 9 --seed 3

Every agent samples its own cruise speed and acceleration limit, and a smooth
Ornstein-Uhlenbeck pace factor varies its speed while moving. The robot uses the
same ORCA policy as the crowd so the animation shows the new environment rather
than a particular learned planner.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from construction_nav.env import generate_scene
from construction_nav.planner import OrcaPlanner
from construction_nav.render_anim import animate_trial


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--agents", type=int, default=9)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--arena", type=float, default=60.0)
    parser.add_argument("--steps", type=int, default=1100)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--dpi", type=int, default=110)
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    scene = generate_scene(seed=args.seed, num_agents=args.agents, arena=args.arena)
    for agent in scene.agents:
        print(
            f"{agent.kind:7s} cruise={agent.nominal_speed:4.2f} m/s  "
            f"accel={agent.max_accel:4.2f} m/s^2"
        )
    written = animate_trial(
        scene,
        out_dir=args.out_dir,
        name="simulation_heterogeneity",
        planner=OrcaPlanner(),
        steps=args.steps,
        fps=args.fps,
        dpi=args.dpi,
    )
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Planner ablations: mode count, blindspot cost and off-road weight.

    python scripts/planner_ablations.py --trials 16

Runs the same randomized sites as ``evaluate_planners.py`` and compares:

* diffusion K=6 vs K=20,
* ``lambda_blind`` = 0 vs 0.5,
* ``lambda_offroad`` = 0 vs 2,
* Trajectron++ and the oracle controls.

It also logs which candidate manoeuvre the joint planner chose at every step
(route / slow / offset / stop / escape), so a high travel/off-road cost can be
attributed to planner behaviour rather than forecast quality.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from construction_nav import config as C
from construction_nav.planner import FixedRadiusPlanner, JointPlanner, OrcaPlanner
from construction_nav.predict import ConstantVelocityPredictor
from construction_nav.trials import PlannerReport, run_trial


class LabelCounter:
    """Wrap a planner and count the chosen manoeuvre label each step."""

    def __init__(self, planner) -> None:
        self.planner = planner
        self.counts: Counter = Counter()

    def __call__(self, env):
        command = self.planner(env)
        self.counts[str(getattr(self.planner, "last_label", "n/a"))] += 1
        return command


def _predictors(checkpoint_dir: Path):
    from construction_nav.predict.diffusion import load_predictor as load_diffusion
    from construction_nav.predict.trajectron import load_predictor as load_trajectron

    diffusion = load_diffusion(checkpoint_dir / "diffusion.pt")
    diffusion20 = load_diffusion(checkpoint_dir / "diffusion.pt")
    diffusion20.n_samples = 20
    trajectron = load_trajectron(checkpoint_dir / "trajectron.pt")
    return diffusion, diffusion20, trajectron


def _planners(checkpoint_dir: Path) -> dict[str, object]:
    diffusion, diffusion20, trajectron = _predictors(checkpoint_dir)
    cv = ConstantVelocityPredictor(horizon=C.HORIZON_STEPS)
    planners: dict[str, object] = {
        "ORCA": OrcaPlanner(),
        "fixed-radius oracle": FixedRadiusPlanner(use_oracle=True),
        "MPC oracle lb=0": JointPlanner(oracle=True, lambda_blind=0.0),
        "MPC oracle lb=0.5": JointPlanner(oracle=True, lambda_blind=0.5),
    }
    for tag, predictor in (("CV", cv), ("diff K=6", diffusion), ("diff K=20", diffusion20),
                           ("traj K=20", trajectron)):
        for lb in (0.0, 0.5):
            for lo in ((0.0, C.LAMBDA_OFFROAD) if tag != "traj K=20" else (C.LAMBDA_OFFROAD,)):
                planners[f"{tag} lb={lb:g} lo={lo:g}"] = JointPlanner(
                    predictor=predictor,
                    lambda_blind=lb,
                    lambda_offroad=lo,
                )
    return planners


def _short(name: str) -> str:
    replacements = {
        "fixed-radius oracle": "fixed oracle",
        "MPC oracle lb=0.5": "MPC lb.5",
        "MPC oracle lb=0": "MPC lb0",
        "traj K=20": "t20",
        "diff K=6": "d6",
        "diff K=20": "d20",
        "CV lb": "CV lb",
        " lo=2": " lo2",
        " lo=0": " lo0",
        " lb=0.5": " lb.5",
        " lb=0": " lb0",
    }
    out = name
    for old, new in replacements.items():
        out = out.replace(old, new)
    return out


def _plot(reports: dict[str, PlannerReport], labels: dict[str, Counter], out_dir: Path) -> list[Path]:
    names = list(reports)
    order = sorted(names, key=lambda n: reports[n].mean_J)
    short = [_short(n) for n in order]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))

    ax = axes[0][0]
    ax.barh(short, [reports[n].mean_J for n in order], color="#4c78a8")
    ax.set_title("J")
    ax.tick_params(axis="y", labelsize=8)
    ax.invert_yaxis()
    ax.grid(alpha=0.3, axis="x")

    ax = axes[0][1]
    ax.barh(short, [reports[n].mean_travel_time for n in order], color="#f58518")
    ax.set_title("travel time (s)")
    ax.tick_params(axis="y", labelsize=8)
    ax.invert_yaxis()
    ax.grid(alpha=0.3, axis="x")

    ax = axes[1][0]
    for i, name in enumerate(order):
        r = reports[name]
        ax.scatter(r.mean_intrusion, r.mean_offroad_integral, s=70,
                   color=plt.cm.tab20(i % 20))
    ax.set_xlabel("intrusion integral")
    ax.set_ylabel("off-road integral (m·s)")
    ax.set_title("Safety / road compliance (short labels in other panels)")
    ax.grid(alpha=0.3)

    ax = axes[1][1]
    labels_order = order[:14]
    bottom = np.zeros(len(labels_order))
    keys = ["route", "slow", "offset", "stop", "escape_turn", "escape_arc", "n/a"]
    for key in keys:
        values = np.array([labels[n].get(key, 0) for n in labels_order], dtype=float)
        if values.sum() == 0:
            continue
        ax.barh([_short(n) for n in labels_order], values, left=bottom, label=key)
        bottom += values
    ax.set_title("chosen manoeuvre counts")
    ax.tick_params(axis="y", labelsize=8)
    ax.invert_yaxis()
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis="x")

    fig.suptitle("Planner ablations (same randomized sites)", y=1.0)
    fig.tight_layout()
    written = []
    for ext in ("png", "pdf"):
        path = out_dir / f"planner_ablations.{ext}"
        fig.savefig(path, dpi=220, bbox_inches="tight")
        written.append(path)
    plt.close(fig)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--agents", type=int, default=C.DEFAULT_AGENTS)
    parser.add_argument("--trials", type=int, default=16)
    parser.add_argument("--seed-start", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    parser.add_argument("--baselines-only", action="store_true")
    args = parser.parse_args()

    planners = _planners(args.checkpoint_dir)
    if args.baselines_only:
        planners = {
            k: v for k, v in planners.items()
            if k in {"ORCA", "fixed-radius oracle"}
        }
    seeds = list(range(args.seed_start, args.seed_start + args.trials))
    reports: dict[str, PlannerReport] = {}
    labels: dict[str, Counter] = {}
    for name, planner in planners.items():
        counter = LabelCounter(planner)
        report = PlannerReport(name=name)
        for seed in seeds:
            report.add(
                run_trial(
                    counter, seed, num_agents=args.agents,
                    max_steps=args.max_steps,
                    lambda_offroad=planner.lambda_offroad
                    if isinstance(planner, JointPlanner) else C.LAMBDA_OFFROAD,
                )
            )
        reports[name] = report
        labels[name] = counter.counts
        print(
            f"{name:<32} J {report.mean_J:7.2f}  travel {report.mean_travel_time:5.1f}  "
            f"intr {report.mean_intrusion:6.2f}  off {report.mean_offroad_integral:5.2f}  "
            f"contacts {report.n_collisions}"
        )

    written = _plot(reports, labels, args.out_dir)
    payload = {
        "agents": args.agents,
        "trials": len(seeds),
        "seed_start": args.seed_start,
        "planners": {
            name: {
                **r.to_json(),
                "labels": dict(labels[name]),
            }
            for name, r in reports.items()
        },
    }
    out = args.out_dir / "planner_ablations.json"
    out.write_text(json.dumps(payload, indent=2))
    for path in [*written, out]:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

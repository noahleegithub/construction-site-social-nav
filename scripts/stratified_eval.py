#!/usr/bin/env python
"""Manoeuvre-stratified predictor diagnostics.

    python scripts/stratified_eval.py --agents 7 --trials 8

Aggregate ADE hides the fact that most windows are straight, constant-speed
motion, where constant velocity is near-optimal. This script reports ADE on
straight, turn, static, start, stop and close-interaction windows separately, so
the regimes where a learned model helps (or does not) are visible.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from construction_nav import config as C
from construction_nav.evaluate import SUBSETS, stratified_errors
from construction_nav.predict import ConstantVelocityPredictor
from construction_nav.render_metrics import plot_stratified


def _load_predictors(checkpoint_dir: Path, log=print):
    predictors: dict[str, object] = {
        "constant velocity": ConstantVelocityPredictor(horizon=C.HORIZON_STEPS)
    }
    dpath = checkpoint_dir / "diffusion.pt"
    tpath = checkpoint_dir / "trajectron.pt"
    if dpath.exists():
        from construction_nav.predict import load_diffusion

        predictors["diffusion"] = load_diffusion(dpath)
    else:
        log(f"  (no {dpath}; skipping diffusion)")
    if tpath.exists():
        from construction_nav.predict import load_trajectron

        predictors["trajectron++"] = load_trajectron(tpath)
    else:
        log(f"  (no {tpath}; skipping Trajectron++)")
    return predictors


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--agents", type=int, default=C.DEFAULT_AGENTS)
    parser.add_argument("--arena", type=float, default=C.ARENA_SIZE)
    parser.add_argument("--steps", type=int, default=90)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--seed-start", type=int, default=100)
    parser.add_argument(
        "--horizons", type=int, nargs="+", default=[4, 8, 16]
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    seeds = list(range(args.seed_start, args.seed_start + args.trials))
    predictors = _load_predictors(args.checkpoint_dir)
    results = {}
    for name, predictor in predictors.items():
        results[name] = stratified_errors(
            predictor,
            seeds,
            horizons=tuple(args.horizons),
            num_agents=args.agents,
            arena=args.arena,
            steps=args.steps,
            stride=args.stride,
        )

    for h in args.horizons:
        print(f"\n=== H{h} (M={args.agents}, {len(seeds)} seeds) ===")
        header = f"{'subset':12s} {'n':>6s} " + " ".join(
            f"{name:>16s}" for name in results
        )
        print(header)
        for subset in SUBSETS:
            counts = [results[name][subset][h][1] for name in results]
            n = max(counts) if counts else 0
            cells = []
            for name in results:
                value = results[name][subset][h][0]
                cells.append(f"{value:16.2f}" if np.isfinite(value) else f"{'-':>16s}")
            print(f"{subset:12s} {n:6d} " + " ".join(cells))

    payload = {
        "num_agents": args.agents,
        "arena": args.arena,
        "seeds": seeds,
        "horizons": args.horizons,
        "results": {
            name: {
                subset: {
                    str(h): {"ade": value, "n": count}
                    for h, (value, count) in by_horizon.items()
                }
                for subset, by_horizon in by_subset.items()
            }
            for name, by_subset in results.items()
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "stratified_eval.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {out}")
    written = plot_stratified(
        results, args.out_dir, horizons=tuple(args.horizons)
    )
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

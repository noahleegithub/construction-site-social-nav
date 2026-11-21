"""Predictor evaluation: ADE/FDE vs forecast horizon and agent count.

Evaluation is *open-loop on closed-loop rollouts*, the standard trajectory
prediction protocol: the environment is advanced under the nominal policy, at
every step the predictor is asked to forecast, and its forecast is compared with
the true positions that the rollout actually visited. This matches exactly how
the training data was produced (see :mod:`construction_nav.data.generate`).

Both unimodal predictors (mean only) and multimodal predictors (``K`` samples,
scored with best-of-K) are supported, so constant velocity, reduced Trajectron++
and the diffusion model can be compared through one function.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from construction_nav import config as C
from construction_nav import metrics
from construction_nav.env import ConstructionEnv, generate_scene

DEFAULT_HORIZONS = (1, 2, 4, 8, 16)


def _seed_torch(seed: int) -> None:
    """Make stochastic predictors reproducible for a scene (torch is optional)."""
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is optional
        return
    torch.manual_seed(int(seed))


@dataclass
class PredictorScore:
    """Per-horizon ADE / FDE (metres) plus bookkeeping."""

    name: str
    ade: dict[int, float] = field(default_factory=dict)
    fde: dict[int, float] = field(default_factory=dict)
    n_steps: int = 0
    n_agents: int = 0

    def row(self) -> str:
        parts = [f"{self.name:<24s}"]
        for h in sorted(self.ade):
            parts.append(f"H{h}:{self.ade[h]:5.2f}/{self.fde[h]:5.2f}")
        return "  ".join(parts)


def evaluate_predictor(
    predictor,
    seeds,
    horizons=DEFAULT_HORIZONS,
    num_agents: int = C.DEFAULT_AGENTS,
    arena: float = C.ARENA_SIZE,
    steps: int = 90,
    stride: int = 1,
) -> PredictorScore:
    """Score ``predictor`` on rollouts of one scene per seed.

    ``stride`` predicts only every ``stride``-th step (the ground truth still
    comes from the full rollout), which keeps the diffusion sampler's cost down
    on a CPU.
    """
    horizons = tuple(sorted(set(horizons)))
    sums = {h: [0.0, 0.0, 0] for h in horizons}   # ade, fde, count

    for seed in seeds:
        scene = generate_scene(seed=int(seed), num_agents=num_agents, arena=arena)
        _seed_torch(int(seed))
        env = ConstructionEnv(scene)
        outputs = []
        for i in range(steps):
            if i % stride == 0:
                outputs.append((i, predictor.predict(env.observe())))
            env.step()

        traj = np.array(env.agent_trajectories, dtype=float)   # (M, T+1, 2)
        n_frames = traj.shape[1]
        for i, out in outputs:
            for h in horizons:
                if i + 1 + h > n_frames:
                    continue
                gt = traj[:, i + 1 : i + 1 + h, :]              # (M, h, 2)
                if out.samples is not None:
                    pred = out.samples[:, :, :h, :]
                    a = metrics.min_ade(pred, gt)
                    f = metrics.min_fde(pred, gt)
                else:
                    pred = out.mean[:, :h, :]
                    a = metrics.ade(pred, gt)
                    f = metrics.fde(pred, gt)
                sums[h][0] += a
                sums[h][1] += f
                sums[h][2] += 1

    score = PredictorScore(
        name=predictor.name,
        n_agents=num_agents,
        n_steps=max(sums[h][2] for h in horizons),
    )
    for h in horizons:
        _, _, count = sums[h]
        if count:
            score.ade[h] = sums[h][0] / count
            score.fde[h] = sums[h][1] / count
    return score


def evaluate_many(
    predictors: dict[str, object],
    seeds,
    horizons=DEFAULT_HORIZONS,
    num_agents: int = C.DEFAULT_AGENTS,
    arena: float = C.ARENA_SIZE,
    steps: int = 90,
    stride: int = 1,
    log=print,
) -> dict[str, PredictorScore]:
    """Score several predictors on the same seeds."""
    results: dict[str, PredictorScore] = {}
    for name, predictor in predictors.items():
        score = evaluate_predictor(
            predictor, seeds, horizons=horizons, num_agents=num_agents,
            arena=arena, steps=steps, stride=stride,
        )
        results[name] = score
        log(score.row())
    return results


def scores_to_json(results: dict[str, PredictorScore], num_agents: int | None = None) -> dict:
    """Serialise a set of scores (per agent count) for a results file."""
    return {
        "num_agents": num_agents,
        "predictors": {
            name: {
                "ade": {str(h): float(v) for h, v in s.ade.items()},
                "fde": {str(h): float(v) for h, v in s.fde.items()},
                "n_steps": s.n_steps,
            }
            for name, s in results.items()
        },
    }


# ---------------------------------------------------------------------------
# Manoeuvre-stratified diagnostics
# ---------------------------------------------------------------------------

SUBSETS = ("all", "straight", "turn", "static", "start", "stop", "interaction")


def stratified_errors(
    predictor,
    seeds,
    horizons=(4, 8, 16),
    num_agents: int = C.DEFAULT_AGENTS,
    arena: float = C.ARENA_SIZE,
    steps: int = 90,
    stride: int = 2,
    interaction_radius: float = 1.5,
) -> dict[str, dict[int, tuple[float, int]]]:
    """Mean ADE per manoeuvre subset, at several horizons.

    Subsets are defined from the *observed* state and the ground-truth future:
    ``straight``/``turn`` require a moving agent, ``static`` is stationary,
    ``start`` is stationary now but moving within the horizon, ``stop`` is moving
    now but nearly stationary at the horizon, and ``interaction`` means another
    agent is within ``interaction_radius`` at prediction time.

    Returns ``{subset: {horizon: (mean_ade, n_agent_frames)}}``.
    """
    horizons = tuple(sorted(set(horizons)))
    sums = {name: {h: [0.0, 0] for h in horizons} for name in SUBSETS}

    for seed in seeds:
        scene = generate_scene(seed=int(seed), num_agents=num_agents, arena=arena)
        _seed_torch(int(seed))
        env = ConstructionEnv(scene)
        frames = []
        for i in range(steps):
            if i % stride == 0:
                frames.append((i, predictor.predict(env.observe())))
            env.step()

        traj = np.array(env.agent_trajectories, dtype=float)
        n_frames = traj.shape[1]
        for i, out in frames:
            h0 = max(0, i - C.HISTORY_STEPS + 1)
            history = traj[:, h0 : i + 1]
            p0 = history[:, -1]
            if history.shape[1] >= 2:
                velocity = (history[:, -1] - history[:, -2]) / C.DT
            else:
                velocity = np.zeros_like(p0)
            speed = np.linalg.norm(velocity, axis=1)
            pairwise = np.linalg.norm(p0[:, None] - p0[None, :], axis=-1)
            np.fill_diagonal(pairwise, np.inf)
            nearest = pairwise.min(axis=1)

            for h in horizons:
                if i + 1 + h > n_frames:
                    continue
                gt = traj[:, i + 1 : i + 1 + h]
                if out.samples is not None:
                    error = np.linalg.norm(
                        out.samples[:, :, :h] - gt[:, None], axis=-1
                    ).min(axis=1).mean(axis=1)
                else:
                    error = np.linalg.norm(
                        out.mean[:, :h] - gt, axis=-1
                    ).mean(axis=1)

                end_disp = np.linalg.norm(gt[:, -1] - p0, axis=1)
                delta = gt[:, -1] - p0
                denom = np.maximum(np.linalg.norm(delta, axis=1) * speed, 1e-9)
                cos_angle = np.sum(delta * velocity, axis=1) / denom
                turn = (speed > 0.05) & (cos_angle < np.cos(np.deg2rad(20.0)))

                masks = {
                    "all": np.ones_like(speed, dtype=bool),
                    "straight": (speed > 0.05) & ~turn,
                    "turn": turn,
                    "static": speed < 0.05,
                    "start": (speed < 0.05) & (end_disp > 0.2),
                    "stop": (speed > 0.2) & (end_disp < 0.2),
                    "interaction": nearest < interaction_radius,
                }
                for name, mask in masks.items():
                    if mask.any():
                        sums[name][h][0] += float(error[mask].sum())
                        sums[name][h][1] += int(mask.sum())

    return {
        name: {
            h: (
                sums[name][h][0] / sums[name][h][1]
                if sums[name][h][1]
                else float("nan"),
                sums[name][h][1],
            )
            for h in horizons
        }
        for name in SUBSETS
    }

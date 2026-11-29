"""Benchmark charts: ADE / FDE versus forecast horizon and agent count."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from construction_nav.evaluate import PredictorScore

# Consistent colours across figures.
COLORS = {
    "constant velocity": "#1f77b4",
    "trajectron++ (reduced)": "#ff7f0e",
    "trajectron++": "#ff7f0e",
    "diffusion (K=6)": "#2ca02c",
    "diffusion": "#2ca02c",
}
FALLBACK = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]


def _color(name: str, i: int) -> str:
    return COLORS.get(name, FALLBACK[i % len(FALLBACK)])


def _save(fig, out_dir, name: str, dpi: int = 220) -> list[Path]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in ("png", "pdf"):
        p = out_path / f"{name}.{ext}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        written.append(p)
    plt.close(fig)
    return written


def plot_ade_vs_horizon(
    results: Mapping[str, PredictorScore],
    out_dir: str | os.PathLike,
    num_agents: int | None = None,
    dpi: int = 220,
) -> list[Path]:
    """Two panels: ADE and FDE against forecast horizon ``H``."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, (name, s) in enumerate(results.items()):
        hs = sorted(s.ade)
        c = _color(name, i)
        axes[0].plot(hs, [s.ade[h] for h in hs], "o-", color=c, label=name)
        axes[1].plot(hs, [s.fde[h] for h in hs], "s--", color=c, label=name)

    for ax, title in zip(axes, ("ADE vs horizon", "FDE vs horizon")):
        ax.set_xlabel("forecast horizon H (steps)")
        ax.set_ylabel("error (m)")
        ax.set_title(title + (f"  (M={num_agents})" if num_agents else ""))
        ax.grid(alpha=0.3)
        ax.set_xticks(sorted({h for s in results.values() for h in s.ade}))
    axes[0].legend(fontsize=9)
    fig.suptitle("Forecast error vs horizon", y=1.02)
    return _save(fig, out_dir, "benchmark_horizon", dpi=dpi)


def plot_training_curves(
    histories: Mapping[str, dict],
    out_dir: str | os.PathLike,
    dpi: int = 220,
) -> list[Path]:
    """Train/val loss curves, plus validation ADE where a model reports it."""
    has_ade = any(hist.get("val_ade_m") for hist in histories.values())
    fig, axes = plt.subplots(
        1, 2 if has_ade else 1,
        figsize=(11.0 if has_ade else 6.5, 4.2),
        squeeze=False,
    )
    ax = axes[0][0]
    for i, (name, hist) in enumerate(histories.items()):
        c = _color(name, i)
        ax.plot(hist["train"], color=c, label=f"{name} (train)")
        if hist.get("val"):
            ax.plot(hist["val"], color=c, linestyle="--", label=f"{name} (val)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss  (MSE for diffusion, marginal NLL/step for Trajectron++)")
    # NLL can be negative, so a log axis would silently drop the useful part of
    # the Trajectron++ curve; symlog shows both signs.
    ax.set_yscale("symlog", linthresh=0.1)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)

    if has_ade:
        ax.set_title("Optimisation")
        ax_ade = axes[0][1]
        for i, (name, hist) in enumerate(histories.items()):
            values = hist.get("val_ade_m")
            if values:
                ax_ade.plot(values, color=_color(name, i), marker="o", ms=2.5,
                            label=name)
        ax_ade.set_xlabel("epoch")
        ax_ade.set_ylabel("best-of-K validation ADE (m)")
        ax_ade.set_title("Validation accuracy")
        ax_ade.grid(alpha=0.3)
        ax_ade.legend(fontsize=8)
        fig.suptitle("Training curves", y=1.02)
    else:
        ax.set_title("Training curves")
    return _save(fig, out_dir, "training_curves", dpi=dpi)


def plot_stratified(
    results: Mapping[str, Mapping[str, Mapping[int, tuple[float, int]]]],
    out_dir: str | os.PathLike,
    horizons: tuple[int, ...] = (8, 16),
    subsets: tuple[str, ...] = (
        "all", "straight", "turn", "static", "start", "stop", "interaction"
    ),
    dpi: int = 220,
) -> list[Path]:
    """Grouped bars of ADE per manoeuvre subset and forecast horizon.

    ``results`` is ``{predictor: {subset: {horizon: (ade, n)}}}``, as returned
    by :func:`construction_nav.evaluate.stratified_errors`.
    """
    names = list(results)
    fig, axes = plt.subplots(
        1, len(horizons), figsize=(6.0 * len(horizons), 3.8), squeeze=False
    )
    positions = np.arange(len(subsets))
    width = 0.8 / max(len(names), 1)
    for ax, horizon in zip(axes[0], horizons):
        for j, name in enumerate(names):
            values = [
                results[name].get(subset, {}).get(horizon, (np.nan, 0))[0]
                for subset in subsets
            ]
            ax.bar(
                positions + (j - (len(names) - 1) / 2.0) * width,
                values,
                width,
                label=name,
                color=_color(name, j),
            )
        ax.set_xticks(positions)
        ax.set_xticklabels(subsets, rotation=25, ha="right", fontsize=8.5)
        ax.set_ylabel("ADE (m)")
        ax.set_title(f"H = {horizon} steps")
        ax.grid(alpha=0.3, axis="y")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Manoeuvre-stratified forecast error (best-of-K)")
    fig.tight_layout()
    return _save(fig, out_dir, "stratified_eval", dpi=dpi)


#: Compact axis labels for the planner names. Keyed by the full display name so
#: the figures stay readable without changing what the tables report.
SHORT_NAMES = {
    "Path following": "path following",
    "ORCA": "ORCA",
    "ORCA + Constant Velocity forecasting": "ORCA + CV",
    "fixed-radius avoidance + perfect trajectory forecasting":
        "fixed-radius + oracle",
    "MPC + perfect trajectory forecasting": "MPC + oracle",
    "joint planner (constant velocity)": "joint CV",
    "joint planner (diffusion)": "joint diffusion",
    "joint planner (trajectron++ (reduced))": "joint Trajectron++",
    "joint planner (diffusion + safety diffusion)": "joint diffusion + safety",
}


def _short_label(name: str) -> str:
    if name in SHORT_NAMES:
        return SHORT_NAMES[name]
    return name.replace("joint planner ", "joint ").replace(" (reduced)", "")


def plot_planner_comparison(
    reports: Mapping[str, object],
    out_dir: str | os.PathLike,
    dpi: int = 220,
) -> list[Path]:
    """Grouped bars: collisions, cost ``J``, intrusion and travel time."""
    names = list(reports)
    order = sorted(names, key=lambda n: reports[n].mean_J)
    colors = [_color(n, i) for i, n in enumerate(order)]

    panels = [
        ("contact events (total)", [reports[n].n_collisions for n in order], None),
        ("cost J", [reports[n].mean_J for n in order], "J"),
        (
            "intrusion integral",
            [reports[n].mean_intrusion for n in order],
            "intrusion_integral",
        ),
        (
            "travel time (s)",
            [reports[n].mean_travel_time for n in order],
            "travel_time",
        ),
        (
            "off-road integral (m·s)",
            [getattr(reports[n], "mean_offroad_integral", 0.0) for n in order],
            None,
        ),
        (
            "blindspot time (s)",
            [getattr(reports[n], "mean_blindspot_time", 0.0) for n in order],
            "blindspot_time",
        ),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 10.5))
    # Horizontal bars keep nine planner labels readable; full names are in the
    # README table.
    short = [_short_label(n) for n in order]
    positions = range(len(order))
    for ax, (title, values, attr) in zip(axes.ravel(), panels):
        xerr = None
        if attr is not None:
            ci = np.array([reports[n].bootstrap_ci(attr) for n in order])
            values_arr = np.asarray(values, dtype=float)
            xerr = np.vstack([values_arr - ci[:, 0], ci[:, 1] - values_arr])
        ax.barh(positions, values, color=colors, xerr=xerr, capsize=2)
        ax.set_title(title)
        ax.set_yticks(list(positions))
        ax.set_yticklabels(short, fontsize=8.5)
        ax.invert_yaxis()
        ax.grid(alpha=0.3, axis="x")
    mean_success = float(np.mean([reports[n].success_rate for n in order]))
    n_trials = len(next(iter(reports.values())).trials)
    fig.suptitle(
        f"Randomized-trial planner comparison  "
        f"(goal reached in {mean_success:.0%} of {n_trials} trials)", y=1.0
    )
    fig.text(
        0.5, -0.01,
        "oracle = the planner is given perfect future trajectories; "
        "velocity forecast = ORCA given constant-velocity predictions; "
        "unmarked planners see only the current state.",
        ha="center", fontsize=8, color="#444444",
    )
    fig.tight_layout()
    return _save(fig, out_dir, "planner_comparison", dpi=dpi)


def plot_lambda_sweep(
    sweeps: Mapping[str, Mapping[float, object]],
    out_dir: str | os.PathLike,
    dpi: int = 220,
) -> list[Path]:
    """Cost / intrusion / travel time as the intrusion weight ``lambda_1`` varies.

    ``sweeps`` maps a series label (e.g. "with safety filter") to its own
    ``{lambda_1: report}`` mapping, so the soft-term trade-off can be shown with
    and without the reactive hard-constraint filter.
    """
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.0))
    for j, (label, sweep) in enumerate(sweeps.items()):
        lambdas = sorted(sweep)
        reports = [sweep[l] for l in lambdas]
        color = FALLBACK[j % len(FALLBACK)]
        for ax, (title, attr) in zip(
            axes,
            (("cost J", "mean_J"), ("intrusion integral", "mean_intrusion"),
             ("travel time (s)", "mean_travel_time"),
             ("off-road integral (m·s)", "mean_offroad_integral")),
        ):
            ax.plot(lambdas, [getattr(r, attr, 0.0) for r in reports], "o-",
                    color=color, label=label)
            ax.set_xlabel(r"$\lambda_1$")
            ax.set_title(title)
            ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(r"Intrusion-weight sweep (joint diffusion planner)", y=1.03)
    return _save(fig, out_dir, "lambda_sweep", dpi=dpi)


def _draw_scene(ax, scene) -> None:
    """Draw the static worksite (hazard field, highways, workstations)."""
    from construction_nav.render import (
        draw_hazard_field,
        draw_highway,
        draw_workstations,
    )

    arena = scene.arena_size
    draw_hazard_field(ax, arena)
    for highway in scene.highways:
        draw_highway(ax, highway, scene)
    draw_workstations(ax, scene)
    return arena


def plot_failure_cases(
    failures,
    out_dir: str | os.PathLike,
    dpi: int = 220,
) -> list[Path]:
    """Grid of failed trials (collisions marked) for the joint planner."""
    from construction_nav.render import STYLE

    if not failures:
        return []
    n = len(failures)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.0 * cols, 6.0 * rows), squeeze=False)
    for ax, (result, env) in zip(axes.ravel(), failures):
        scene = env.scene
        arena = scene.arena_size
        _draw_scene(ax, scene)
        for i, traj in enumerate(env.agent_trajectories):
            arr = np.array(traj)
            kind = scene.agents[i].kind
            ax.plot(arr[:, 0], arr[:, 1], color=STYLE[kind]["color"], lw=1.0, alpha=0.7)
        robot = np.array(env.robot_trajectory)
        ax.plot(robot[:, 0], robot[:, 1], color=STYLE["robot_color"], lw=2.2, label="robot")
        ax.plot(robot[0, 0], robot[0, 1], marker="o", ms=8, color=STYLE["robot_color"],
                markeredgecolor="black")
        goal = scene.final_goal_pos
        ax.plot(goal[0], goal[1], marker="*", ms=18, color=STYLE["goal_color"],
                markeredgecolor="black", label="goal")

        # Highlight steps where the robot was inside another agent's collision disk.
        robot_arr = robot
        worst = None
        for i, traj in enumerate(env.agent_trajectories):
            arr = np.array(traj)
            k = min(len(arr), len(robot_arr))
            d = np.linalg.norm(arr[:k] - robot_arr[:k], axis=-1)
            hit = d < scene.agents[i].D_S
            if hit.any():
                ax.plot(robot_arr[:k][hit, 0], robot_arr[:k][hit, 1], "o",
                        ms=7, mfc="none", mec="red", mew=1.6)
                if worst is None or d.min() < worst:
                    worst = d.min()
        ax.set_xlim(0, arena)
        ax.set_ylim(0, arena)
        ax.set_aspect("equal")
        ax.set_title(
            f"seed={result.seed}  reached={result.reached}  "
            f"contact events={result.n_collision_events}  "
            f"intrusion={result.intrusion_integral:.1f}",
            fontsize=10,
        )
        ax.legend(fontsize=8, loc="upper left")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Failure / hard cases (joint diffusion planner)", y=0.995)
    fig.tight_layout()
    return _save(fig, out_dir, "failure_cases", dpi=dpi)


def plot_ade_vs_agents(
    by_agents: Mapping[int, Mapping[str, PredictorScore]],
    out_dir: str | os.PathLike,
    horizon: int = 16,
    dpi: int = 220,
) -> list[Path]:
    """ADE / FDE at a fixed horizon against the number of agents ``M``."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    agents = sorted(by_agents)
    names = list(next(iter(by_agents.values())).keys())
    for i, name in enumerate(names):
        c = _color(name, i)
        ade = [by_agents[m][name].ade.get(horizon, np.nan) for m in agents]
        fde = [by_agents[m][name].fde.get(horizon, np.nan) for m in agents]
        axes[0].plot(agents, ade, "o-", color=c, label=name)
        axes[1].plot(agents, fde, "s--", color=c, label=name)

    for ax, title in zip(axes, (f"ADE at H={horizon}", f"FDE at H={horizon}")):
        ax.set_xlabel("number of agents M")
        ax.set_ylabel("error (m)")
        ax.set_title(title)
        ax.set_xticks(agents)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=9)
    fig.suptitle("Forecast error vs agent count", y=1.02)
    return _save(fig, out_dir, "benchmark_agents", dpi=dpi)

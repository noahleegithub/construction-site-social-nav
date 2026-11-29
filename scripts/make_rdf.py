#!/usr/bin/env python
"""Plot the directional 2-D BEV blindspot RDF.

    python scripts/make_rdf.py --scenes 12 --agents 9

Aggregates ``g(r, theta)`` over closed-loop rollouts.  Three ego classes are
compared: humans, humans carrying a load, and vehicles.  The left panel shows
the radial sensor envelope in the forward and blind sectors; the right panel is
the angularly resolved field for vehicles.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from construction_nav import config as C
from construction_nav.env import ConstructionEnv, generate_scene
from construction_nav.perception import rdf_counts, rdf_from_counts
from construction_nav.planner import OrcaPlanner


CLASSES = ("human", "human+load", "vehicle")


def _class_of(agent) -> str:
    if agent.kind == "vehicle":
        return "vehicle"
    return "human+load" if agent.carrying else "human"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--scenes", type=int, default=12)
    parser.add_argument("--agents", type=int, default=9)
    parser.add_argument("--steps", type=int, default=90)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--nr", type=int, default=20)
    parser.add_argument("--ntheta", type=int, default=24)
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    r_max = 10.0
    counts = {k: np.zeros((args.nr, args.ntheta)) for k in CLASSES}
    vis = {k: np.zeros((args.nr, args.ntheta)) for k in CLASSES}
    n_points = {k: 0 for k in CLASSES}

    planner = OrcaPlanner()
    for scene_idx in range(args.scenes):
        scene = generate_scene(seed=args.seed + scene_idx, num_agents=args.agents)
        env = ConstructionEnv(scene)
        profiles = [
            a.profile or None for a in scene.agents
        ]
        for step in range(args.steps):
            env.step(planner(env))
            if step % args.stride:
                continue
            points = np.array([a.pos for a in scene.agents] + [env.robot.pos])
            for i, agent in enumerate(scene.agents):
                key = _class_of(agent)
                profile = profiles[i]
                if profile is None:
                    continue
                # All entities except the ego itself.
                others = np.delete(points, i, axis=0)
                c, v = rdf_counts(
                    agent.pos, agent.theta, others, profile,
                    r_max=r_max, n_r=args.nr, n_theta=args.ntheta,
                )
                counts[key] += c
                vis[key] += v
                n_points[key] += len(others)

    r_edges = np.linspace(0.0, r_max, args.nr + 1)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    t_edges = np.linspace(-np.pi, np.pi, args.ntheta + 1)
    t_centers = np.degrees(0.5 * (t_edges[:-1] + t_edges[1:]))

    fig, (ax_r, ax_p) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    colors = {"human": "#1f77b4", "human+load": "#ff7f0e", "vehicle": "#2ca02c"}
    for key in CLASSES:
        rho0 = n_points[key] / (np.pi * r_max**2) if n_points[key] else 1.0
        g_agent, g_sensor = rdf_from_counts(
            counts[key], vis[key], r_max, rho0
        )
        front = np.abs(t_centers) <= 60.0
        rear = np.abs(t_centers) >= 120.0
        ax_r.plot(r_centers, g_sensor[:, front].mean(axis=1),
                  color=colors[key], lw=1.8,
                  label=f"{key}: forward")
        ax_r.plot(r_centers, g_sensor[:, rear].mean(axis=1),
                  color=colors[key], lw=1.3, ls="--",
                  label=f"{key}: blind")
    ax_r.set_xlabel("range r (m)")
    ax_r.set_ylabel("sensor RDF  g_sensor(r, θ)")
    ax_r.set_title("Forward vs blind sector")
    ax_r.grid(alpha=0.3)
    ax_r.legend(fontsize=7, ncol=2)

    rho0 = n_points["vehicle"] / (np.pi * r_max**2) if n_points["vehicle"] else 1.0
    _, g_vehicle = rdf_from_counts(
        counts["vehicle"], vis["vehicle"], r_max, rho0
    )
    image = ax_p.imshow(
        g_vehicle, aspect="auto", origin="lower",
        extent=[-180.0, 180.0, 0.0, r_max], cmap="magma",
    )
    ax_p.set_xlabel("bearing θ (deg)")
    ax_p.set_ylabel("range r (m)")
    ax_p.set_title("Vehicle g_sensor(r, θ)")
    fig.colorbar(image, ax=ax_p, label="g_sensor")
    fig.suptitle("Directional 2-D BEV blindspot RDF", y=1.02)
    fig.tight_layout()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"rdf_visibility.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / 'rdf_visibility.png'}")


if __name__ == "__main__":
    main()

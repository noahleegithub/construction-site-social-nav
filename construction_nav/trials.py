"""Randomized-trial evaluation of robot planners (design Section 5).

Runs a planner on a batch of randomized construction sites and aggregates the
time-budget cost ``J = T_travel + lambda_s * T_safety + lambda_f * T_freeze
+ lambda_r * T_offroad + lambda_b * (T_blind - beta * T_seen)``, where every
term is in seconds. Used by ``scripts/evaluate_planners.py`` for the planner
comparison, the ``lambda`` sweeps and the failure-case study.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from construction_nav import config as C
from construction_nav.env import ConstructionEnv, generate_scene
from construction_nav.metrics import summarize_trial

DEFAULT_MAX_STEPS = 4000


@dataclass
class TrialResult:
    """Outcome of one closed-loop trial."""

    seed: int
    num_agents: int
    reached: bool
    travel_time: float
    intrusion_integral: float
    freeze_time: float
    n_collision_steps: int
    J: float
    offroad_integral: float = 0.0
    offroad_time: float = 0.0
    goals_reached: int = 0
    # Distinct contact episodes, summed over agents: an agent that stays inside
    # the hard radius for ten steps contributes one, not ten.
    n_collision_events: int = 0
    # Agent-agent overlap is reported, not corrected: pure ORCA has no
    # positional sweep at dt = 0.5 s.
    n_agent_overlap_steps: int = 0
    n_agent_overlap_events: int = 0
    max_agent_penetration: float = 0.0
    blindspot_time: float = 0.0
    blindspot_integral: float = 0.0
    n_blindspot_entries: int = 0
    #: Smoothed D_C occupancy in seconds (the J safety term).
    safety_time: float = 0.0
    #: Agent-seconds spent passing inside an agent's visible sector while moving.
    seen_time: float = 0.0
    #: Signed blind/seen time used in J: blind_time - beta * seen_time.
    blind_cost: float = 0.0

    @property
    def collided(self) -> bool:
        return self.n_collision_events > 0


def _seed_torch(seed: int) -> None:
    """Make the stochastic diffusion sampler reproducible for a trial.

    Imported lazily so the core trial harness still runs without PyTorch.
    """
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is optional
        return
    torch.manual_seed(int(seed))


def run_trial(
    planner,
    seed: int,
    num_agents: int = C.DEFAULT_AGENTS,
    arena: float = C.ARENA_SIZE,
    max_steps: int = DEFAULT_MAX_STEPS,
    lambda_safety: float = 1.0,
    lambda_freeze: float = 0.5,
    lambda_offroad: float | None = None,
    lambda_blind: float | None = None,
    beta_seen: float | None = None,
    return_env: bool = False,
) -> TrialResult | tuple[TrialResult, ConstructionEnv]:
    """Run one closed-loop trial and summarise it.

    ``planner=None`` runs the built-in goal-seeking path follower, which is
    the no-avoidance floor of the comparison.
    """
    scene = generate_scene(seed=seed, num_agents=num_agents, arena=arena)
    _seed_torch(int(seed))
    env = ConstructionEnv(scene)
    reached = False
    for _ in range(max_steps):
        info = env.step(None if planner is None else planner(env))
        if info.robot_reached_goal:
            # Keep going to the next goal; the run ends after the last one.
            if not env.advance_robot_goal():
                reached = True
                break
    summary = summarize_trial(
        env, lambda_safety, lambda_freeze, lambda_offroad,
        lambda_blind=lambda_blind, beta_seen=beta_seen,
    )
    result = TrialResult(
        seed=int(seed),
        num_agents=int(num_agents),
        reached=bool(reached),
        travel_time=float(summary["travel_time"]),
        intrusion_integral=float(summary["intrusion_integral"]),
        freeze_time=float(summary["freeze_time"]),
        n_collision_steps=int(summary["n_collision_steps"]),
        J=float(summary["J"]),
        offroad_integral=float(summary["offroad_integral"]),
        offroad_time=float(summary["offroad_time"]),
        goals_reached=int(env.robot.goals_reached),
        n_collision_events=int(summary["n_collision_events"]),
        n_agent_overlap_steps=int(summary["n_agent_overlap_steps"]),
        n_agent_overlap_events=int(summary["n_agent_overlap_events"]),
        max_agent_penetration=float(summary["max_agent_penetration"]),
        blindspot_time=float(summary["blindspot_time"]),
        blindspot_integral=float(summary["blindspot_integral"]),
        n_blindspot_entries=int(summary["n_blindspot_entries"]),
        safety_time=float(summary["safety_time"]),
        seen_time=float(summary["seen_time"]),
        blind_cost=float(
            summary["blindspot_time"] - C.BETA_SEEN * summary["seen_time"]
        ),
    )
    if return_env:
        return result, env
    return result


@dataclass
class PlannerReport:
    """Aggregated results for one planner over a set of trials."""

    name: str
    trials: list[TrialResult] = field(default_factory=list)

    def add(self, result: TrialResult) -> None:
        self.trials.append(result)

    # -- aggregates --------------------------------------------------------

    def _mean(self, attr: str) -> float:
        return float(np.mean([getattr(t, attr) for t in self.trials])) if self.trials else 0.0

    @property
    def success_rate(self) -> float:
        return float(np.mean([t.reached for t in self.trials])) if self.trials else 0.0

    @property
    def collision_rate(self) -> float:
        return float(np.mean([t.collided for t in self.trials])) if self.trials else 0.0

    @property
    def mean_J(self) -> float:
        return self._mean("J")

    @property
    def mean_travel_time(self) -> float:
        return self._mean("travel_time")

    @property
    def mean_intrusion(self) -> float:
        return self._mean("intrusion_integral")

    @property
    def mean_safety_time(self) -> float:
        return self._mean("safety_time")

    @property
    def mean_seen_time(self) -> float:
        return self._mean("seen_time")

    @property
    def mean_blind_cost(self) -> float:
        return self._mean("blind_cost")

    @property
    def mean_freeze_time(self) -> float:
        return self._mean("freeze_time")

    @property
    def mean_offroad_integral(self) -> float:
        return self._mean("offroad_integral")

    @property
    def mean_offroad_time(self) -> float:
        return self._mean("offroad_time")

    @property
    def mean_agent_overlap_steps(self) -> float:
        return self._mean("n_agent_overlap_steps")

    @property
    def mean_agent_overlap_events(self) -> float:
        return self._mean("n_agent_overlap_events")

    @property
    def mean_max_agent_penetration(self) -> float:
        return self._mean("max_agent_penetration")

    @property
    def mean_blindspot_time(self) -> float:
        return self._mean("blindspot_time")

    @property
    def mean_blindspot_integral(self) -> float:
        return self._mean("blindspot_integral")

    @property
    def total_blindspot_entries(self) -> int:
        return int(sum(t.n_blindspot_entries for t in self.trials))

    def bootstrap_ci(
        self, attr: str, n_boot: int = 2000, seed: int = 0, level: float = 0.95
    ) -> tuple[float, float]:
        """Percentile bootstrap interval for the per-trial mean of ``attr``."""
        values = np.array([float(getattr(t, attr)) for t in self.trials], float)
        if values.size < 2:
            mean = float(values.mean()) if values.size else 0.0
            return mean, mean
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, values.size, size=(n_boot, values.size))
        means = values[idx].mean(axis=1)
        lo, hi = np.percentile(means, [(1 - level) * 50, 100 - (1 - level) * 50])
        return float(lo), float(hi)

    @property
    def n_collisions(self) -> int:
        """Total contact episodes over all trials (the headline count)."""
        return int(sum(t.n_collision_events for t in self.trials))

    @property
    def n_collision_steps(self) -> int:
        """Total violating steps; kept to show how long contacts lasted."""
        return int(sum(t.n_collision_steps for t in self.trials))

    def to_json(self) -> dict:
        return {
            "planner": self.name,
            "n_trials": len(self.trials),
            "success_rate": self.success_rate,
            "collision_rate": self.collision_rate,
            "n_collision_events": self.n_collisions,
            "n_collision_steps": self.n_collision_steps,
            "mean_J": self.mean_J,
            "mean_travel_time": self.mean_travel_time,
            "mean_safety_time": self.mean_safety_time,
            "mean_intrusion": self.mean_intrusion,
            "mean_freeze_time": self.mean_freeze_time,
            "mean_offroad_integral": self.mean_offroad_integral,
            "mean_offroad_time": self.mean_offroad_time,
            "mean_agent_overlap_steps": self.mean_agent_overlap_steps,
            "mean_agent_overlap_events": self.mean_agent_overlap_events,
            "mean_max_agent_penetration": self.mean_max_agent_penetration,
            "mean_blindspot_time": self.mean_blindspot_time,
            "mean_seen_time": self.mean_seen_time,
            "mean_blind_cost": self.mean_blind_cost,
            "mean_blindspot_integral": self.mean_blindspot_integral,
            "n_blindspot_entries": self.total_blindspot_entries,
            "ci": {
                "J": self.bootstrap_ci("J"),
                "travel_time": self.bootstrap_ci("travel_time"),
                "safety_time": self.bootstrap_ci("safety_time"),
                "intrusion_integral": self.bootstrap_ci("intrusion_integral"),
                "blindspot_time": self.bootstrap_ci("blindspot_time"),
                "seen_time": self.bootstrap_ci("seen_time"),
            },
            "trials": [t.__dict__ for t in self.trials],
        }


def evaluate_planners(
    planners: dict[str, object],
    seeds,
    num_agents: int = C.DEFAULT_AGENTS,
    arena: float = C.ARENA_SIZE,
    max_steps: int = DEFAULT_MAX_STEPS,
    lambda_safety: float = 1.0,
    lambda_freeze: float = 0.5,
    lambda_offroad: float | None = None,
    lambda_blind: float | None = None,
    beta_seen: float | None = None,
    log=print,
) -> dict[str, PlannerReport]:
    """Run every planner on the same randomized sites and aggregate."""
    seeds = list(seeds)
    reports: dict[str, PlannerReport] = {}
    for name, planner in planners.items():
        report = PlannerReport(name=name)
        for seed in seeds:
            report.add(
                run_trial(
                    planner, seed, num_agents=num_agents, arena=arena,
                    max_steps=max_steps, lambda_safety=lambda_safety,
                    lambda_freeze=lambda_freeze, lambda_offroad=lambda_offroad,
                    lambda_blind=lambda_blind, beta_seen=beta_seen,
                )
            )
        reports[name] = report
        log(
            f"{name:<32} success {report.success_rate:5.1%}  "
            f"J {report.mean_J:7.2f}  T {report.mean_travel_time:5.1f}s  "
            f"safety {report.mean_safety_time:6.2f}s  "
            f"offroad {report.mean_offroad_time:5.2f}s  "
            f"contacts {report.n_collisions} ({report.n_collision_steps} steps)  "
            f"agent-overlap {report.mean_agent_overlap_steps:5.1f} steps  "
            f"blind {report.mean_blindspot_time:5.1f}s  "
            f"seen {report.mean_seen_time:5.1f}s"
        )
    return reports


def collect_failure_cases(
    planner,
    seeds,
    num_agents: int = C.DEFAULT_AGENTS,
    arena: float = C.ARENA_SIZE,
    max_steps: int = DEFAULT_MAX_STEPS,
    limit: int = 4,
    log=print,
) -> list[tuple[TrialResult, ConstructionEnv]]:
    """Return the ``limit`` hardest trials: genuine failures first, then near-misses.

    Ranked by (timed out, collided, intrusion, cost), so the figure always shows
    the worst cases even when the planner never outright fails.
    """
    results: list[tuple[TrialResult, ConstructionEnv]] = []
    for seed in seeds:
        result, env = run_trial(
            planner, seed, num_agents=num_agents, arena=arena,
            max_steps=max_steps, return_env=True,
        )
        results.append((result, env))

    if not results:
        return []
    results.sort(
        key=lambda item: (
            item[0].reached,
            item[0].n_collision_events == 0,
            -item[0].safety_time,
            -item[0].J,
        )
    )
    chosen = results[:limit]
    for result, _env in chosen:
        log(
            f"case seed={result.seed} reached={result.reached} "
            f"contacts={result.n_collision_events} "
            f"safety={result.safety_time:.2f}s t={result.travel_time:.1f}s"
        )
    return chosen

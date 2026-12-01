"""Evaluation metrics: ADE / FDE (Eq. (1)), barrier terms (Eq. (2)), cost J.

``J`` is a time budget in seconds: travel time plus the time spent inside the
safety bubbles, frozen, truly off the road, and moving through other agents'
blind sectors (minus a small credit for passing in their view). ``Eq. (3)``'s
distance integrals are still computed as diagnostics but no longer enter ``J``.

All functions take plain ``numpy`` arrays so they can score any predictor or
planner without depending on the model implementations.

Conventions
-----------
* A prediction is ``(..., H, 2)`` positions (meters); ground truth matches.
* A multi-modal prediction adds a leading mode axis: ``(K, M, H, 2)`` or
  ``(M, K, H, 2)`` depending on the predictor; helpers accept either the last
  two axes as ``(H, 2)``.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Displacement errors  (Eq. (1))
# ---------------------------------------------------------------------------


def ade(pred: np.ndarray, gt: np.ndarray) -> float:
    """Average displacement error over all agents and forecast steps."""
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)
    return float(np.mean(np.linalg.norm(pred - gt, axis=-1)))


def fde(pred: np.ndarray, gt: np.ndarray) -> float:
    """Final displacement error averaged over agents."""
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)
    return float(np.mean(np.linalg.norm(pred[..., -1, :] - gt[..., -1, :], axis=-1)))


def min_ade(pred_samples: np.ndarray, gt: np.ndarray) -> float:
    """Best-of-K ADE: minimum over modes, averaged over agents and steps.

    ``pred_samples`` is ``(M, K, H, 2)``; ``gt`` is ``(M, H, 2)``.
    """
    pred_samples = np.asarray(pred_samples, dtype=float)
    gt = np.asarray(gt, dtype=float)
    per_mode = np.linalg.norm(pred_samples - gt[:, None, :, :], axis=-1)  # (M,K,H)
    per_agent_step = per_mode.min(axis=1)                                # (M,H)
    return float(np.mean(per_agent_step))


def min_fde(pred_samples: np.ndarray, gt: np.ndarray) -> float:
    """Best-of-K final displacement error.

    ``pred_samples`` is ``(M, K, H, 2)``; ``gt`` is ``(M, H, 2)``.
    """
    pred_samples = np.asarray(pred_samples, dtype=float)
    gt = np.asarray(gt, dtype=float)
    per_mode = np.linalg.norm(
        pred_samples[..., -1, :] - gt[:, None, -1, :], axis=-1
    )  # (M,K)
    return float(np.mean(per_mode.min(axis=1)))


def displacement_curve(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Per-step mean displacement error, shape ``(H,)`` (for error-vs-horizon plots)."""
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)
    return np.linalg.norm(pred - gt, axis=-1).mean(axis=0)


# ---------------------------------------------------------------------------
# Barrier terms  (Eq. (2))
# ---------------------------------------------------------------------------


def h_S(p: np.ndarray, q: np.ndarray, D_S: float) -> float:
    """Hard collision term: ``||p - q||^2 - D_S^2`` (>= 0 is collision-free)."""
    return float(np.sum((np.asarray(p) - np.asarray(q)) ** 2) - D_S**2)


def h_C(p: np.ndarray, q: np.ndarray, D_C: float) -> float:
    """Safety-radius term: ``||p - q||^2 - D_C^2`` (>= 0 is non-intrusive)."""
    return float(np.sum((np.asarray(p) - np.asarray(q)) ** 2) - D_C**2)


def agent_overlap_terms(
    agent_pos: np.ndarray, D_S: np.ndarray
) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
    """Pairwise agent-body penetration, positive when two agents overlap.

    Returns ``((i_index, j_index), penetration)`` for every unordered pair.
    ``penetration = D_S_i + D_S_j - ||p_i - p_j||`` in metres, so it is
    positive when the two body disks intersect. The environment records these
    terms because pure ORCA has no positional correction at ``dt = 0.5 s``.
    """
    pos = np.asarray(agent_pos, dtype=float)
    radii = np.asarray(D_S, dtype=float)
    n = len(pos)
    if n < 2:
        empty = np.zeros(0, dtype=int)
        return (empty, empty), np.zeros(0)
    iu = np.triu_indices(n, 1)
    dist = np.linalg.norm(pos[iu[0]] - pos[iu[1]], axis=-1)
    body = radii[iu[0]] + radii[iu[1]]
    return iu, body - dist


def min_h_S(robot_pos: np.ndarray, agent_pos: np.ndarray, D_S: np.ndarray) -> float:
    """Minimum hard term between the robot and every agent."""
    agent_pos = np.asarray(agent_pos, dtype=float)
    D_S = np.asarray(D_S, dtype=float)
    terms = np.sum((agent_pos - np.asarray(robot_pos)) ** 2, axis=-1) - D_S**2
    return float(terms.min()) if terms.size else float("inf")


def min_h_C(robot_pos: np.ndarray, agent_pos: np.ndarray, D_C: np.ndarray) -> float:
    """Minimum safety term between the robot and every agent."""
    agent_pos = np.asarray(agent_pos, dtype=float)
    D_C = np.asarray(D_C, dtype=float)
    terms = np.sum((agent_pos - np.asarray(robot_pos)) ** 2, axis=-1) - D_C**2
    return float(terms.min()) if terms.size else float("inf")


def intrusion(robot_pos: np.ndarray, agent_pos: np.ndarray, D_C: np.ndarray) -> np.ndarray:
    """Per-agent ``max(0, -h_C)`` -- the Eq. (3) integrand."""
    agent_pos = np.asarray(agent_pos, dtype=float)
    D_C = np.asarray(D_C, dtype=float)
    h = np.sum((agent_pos - np.asarray(robot_pos)) ** 2, axis=-1) - D_C**2
    return np.maximum(0.0, -h)


def safety_deficit(distance, D_C) -> np.ndarray:
    """Smoothed, normalised keep-out occupancy: ``max(0, 1 - (d / D_C)^2)``.

    This is the old ``max(0, -h_C)`` divided by ``D_C^2``, so it is dimensionless
    and its time integral is in seconds. It equals 1 at the agent's centre and
    falls smoothly to 0 at ``d = D_C``, with zero gradient at the boundary.
    """
    d = np.asarray(distance, dtype=float)
    dc = np.maximum(np.asarray(D_C, dtype=float), 1e-9)
    return np.maximum(0.0, 1.0 - (d / dc) ** 2)


# ---------------------------------------------------------------------------
# Navigation cost  (Eq. (3))
# ---------------------------------------------------------------------------


def navigation_cost(
    travel_time: float,
    safety_time: float,
    freeze_time: float,
    offroad_time: float = 0.0,
    blind_time: float = 0.0,
    seen_time: float = 0.0,
    lambda_safety: float = 1.0,
    lambda_freeze: float = 0.5,
    lambda_offroad: float = 1.0,
    lambda_blind: float = 1.0,
    beta_seen: float = 0.25,
) -> float:
    """``J`` as a time budget in seconds.

    ``J = T_travel + lambda_s * T_safety + lambda_f * T_freeze
    + lambda_r * T_offroad + lambda_b * (T_blind - beta * T_seen)``.

    Every term is a duration, so each lambda is a price in seconds of delay per
    second of the corresponding condition. ``T_safety`` is the smoothed
    keep-out occupancy ``integral(sum max(0, 1 - (d / D_C)^2) dt)``, i.e. the
    old Eq. (3) intrusion integrand divided by ``D_C^2``. ``T_blind`` and
    ``T_seen`` only accrue while the robot is moving and the agent is inside the
    interaction radius, and ``beta_seen < 1`` keeps the visibility credit from
    ever outweighing a blind pass.
    """
    return float(
        travel_time
        + lambda_safety * safety_time
        + lambda_freeze * freeze_time
        + lambda_offroad * offroad_time
        + lambda_blind * (blind_time - beta_seen * seen_time)
    )


def summarize_trial(
    env,
    lambda_safety: float = 1.0,
    lambda_freeze: float = 0.5,
    lambda_offroad: float | None = None,
    lambda_blind: float | None = None,
    beta_seen: float | None = None,
) -> dict:
    """Collapse a finished :class:`~construction_nav.env.ConstructionEnv` run.

    Returns the time components of Eq. (3) plus collision stats. The legacy
    distance integrals (``intrusion_integral``, ``offroad_integral``) are kept
    as diagnostics but no longer enter ``J``.
    """
    from construction_nav import config as C

    if lambda_offroad is None:
        lambda_offroad = C.LAMBDA_OFFROAD
    if lambda_blind is None:
        lambda_blind = C.LAMBDA_BLIND
    if beta_seen is None:
        beta_seen = C.BETA_SEEN
    J = navigation_cost(
        env.travel_time,
        getattr(env, "safety_time", 0.0),
        env.freeze_time,
        offroad_time=getattr(env, "offroad_time", 0.0),
        blind_time=getattr(env, "blindspot_time", 0.0),
        seen_time=getattr(env, "seen_time", 0.0),
        lambda_safety=lambda_safety,
        lambda_freeze=lambda_freeze,
        lambda_offroad=lambda_offroad,
        lambda_blind=lambda_blind,
        beta_seen=beta_seen,
    )
    return {
        "travel_time": env.travel_time,
        "safety_time": getattr(env, "safety_time", 0.0),
        "intrusion_integral": env.intrusion_integral,
        "freeze_time": env.freeze_time,
        "offroad_time": getattr(env, "offroad_time", 0.0),
        "offroad_integral": getattr(env, "offroad_integral", 0.0),
        "blindspot_time": getattr(env, "blindspot_time", 0.0),
        "seen_time": getattr(env, "seen_time", 0.0),
        "blindspot_integral": getattr(env, "blindspot_integral", 0.0),
        "n_collision_steps": env.n_collision_steps,
        "n_collision_events": env.n_collision_events,
        "n_agent_overlap_steps": getattr(env, "n_agent_overlap_steps", 0),
        "n_agent_overlap_events": getattr(env, "n_agent_overlap_events", 0),
        "max_agent_penetration": getattr(env, "max_agent_penetration", 0.0),
        "n_blindspot_entries": getattr(env, "n_blindspot_entries", 0),
        "collided": env.n_collision_steps > 0,
        "J": J,
    }

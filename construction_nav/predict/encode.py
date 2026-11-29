"""Shared observation -> tensor conversion for the joint (all-entities) models.

The learned predictors see ``N = M + 1`` entities: the ``M`` agents followed by
the robot (matching :func:`construction_nav.env.observe`). Positions are divided
by the arena so the models are scale-free.
"""

from __future__ import annotations

import numpy as np
import torch

from construction_nav import config as C
from construction_nav.data import KIND_TO_ID, ROBOT_KIND_ID, STATE_TO_ID
from construction_nav.env import Observation
from construction_nav.perception import VIS_FEATURES, observation_visibility

ROBOT_STATE_ID = STATE_TO_ID["moving"]


def obs_tensors(
    obs: Observation, device: str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Return ``(hist, kind, state, map, visibility)`` with a batch axis."""
    hist = np.concatenate([obs.histories, obs.robot_history[None]], axis=0)
    hist = hist / float(obs.arena)
    kind = np.array(
        [KIND_TO_ID[k] for k in obs.agent_kind] + [ROBOT_KIND_ID], dtype=np.int64
    )
    state = np.array(
        [STATE_TO_ID[s] for s in obs.agent_state] + [ROBOT_STATE_ID], dtype=np.int64
    )

    vis = getattr(obs, "visibility", None)
    if vis is None:
        vis = observation_visibility(obs)
    vis = np.concatenate(
        [np.asarray(vis, dtype=np.float32).reshape(-1, VIS_FEATURES),
         np.zeros((1, VIS_FEATURES), dtype=np.float32)],
        axis=0,
    )

    map_patch = None
    road_map = getattr(obs, "road_map", None)
    if road_map is not None and road_map.has_geometry:
        context = C.MAP_CONTEXT_FRAC * float(obs.arena)
        positions = np.concatenate([obs.agent_pos, obs.robot_pos[None]], axis=0)
        headings = np.concatenate(
            [
                np.stack(
                    [np.cos(obs.agent_theta), np.sin(obs.agent_theta)], axis=-1
                )
                if len(obs.agent_theta)
                else np.zeros((0, 2)),
                np.array([[np.cos(obs.robot_theta), np.sin(obs.robot_theta)]]),
            ],
            axis=0,
        )
        map_patch = np.stack(
            [
                road_map.patch(positions[k], headings[k], context, C.MAP_PATCH)
                for k in range(len(positions))
            ],
            axis=0,
        )[None]

    return (
        torch.as_tensor(hist, dtype=torch.float32, device=device)[None],
        torch.as_tensor(kind, device=device)[None],
        torch.as_tensor(state, device=device)[None],
        (
            torch.as_tensor(map_patch, dtype=torch.float32, device=device)
            if map_patch is not None
            else None
        ),
        torch.as_tensor(vis, dtype=torch.float32, device=device)[None],
    )

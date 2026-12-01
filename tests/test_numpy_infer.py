"""Parity between the torch predictors and the torch-free Robotarium port."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from construction_nav.env import ConstructionEnv
from construction_nav.numpy_infer import blob_from_checkpoint, from_blob, from_checkpoint
from construction_nav.predict.diffusion import load_predictor as load_diffusion
from construction_nav.predict.trajectron import load_predictor as load_trajectron
from construction_nav.robotarium.arena import robotarium_scene


@pytest.fixture(scope="module")
def mini_env():
    env = ConstructionEnv(robotarium_scene(seed=11, num_agents=5), dt=0.5)
    for _ in range(10):
        env.step()
    return env


def test_trajectron_numpy_matches_torch(mini_env):
    obs = mini_env.observe()
    reference = load_trajectron("checkpoints/trajectron.pt").predict(obs)
    ported = from_checkpoint("checkpoints/trajectron.pt").predict(obs)
    assert np.abs(reference.samples - ported.samples).max() < 1e-4
    assert np.abs(reference.weights - ported.weights).max() < 1e-6
    assert np.abs(reference.mean - ported.mean).max() < 1e-4


def test_diffusion_numpy_matches_torch(mini_env):
    obs = mini_env.observe()
    reference_model = load_diffusion("checkpoints/diffusion.pt")
    n = len(obs.agent_kind) + 1
    noise = torch.randn(reference_model.n_samples, n, reference_model.horizon * 2)
    reference = reference_model.predict(obs, noise=noise)
    ported = from_checkpoint("checkpoints/diffusion.pt").predict(
        obs, noise=noise.numpy()
    )
    assert np.abs(reference.samples - ported.samples).max() < 1e-4
    assert np.abs(reference.mean - ported.mean).max() < 1e-4


def test_embedded_blob_round_trips(mini_env):
    """The float16 blob that ships must stay within a millimetre of torch."""
    obs = mini_env.observe()
    reference = load_trajectron("checkpoints/trajectron.pt").predict(obs)
    ported = from_blob(blob_from_checkpoint("checkpoints/trajectron.pt")).predict(obs)
    assert np.abs(reference.samples - ported.samples).max() < 1e-3
    assert np.abs(reference.weights - ported.weights).max() < 1e-4

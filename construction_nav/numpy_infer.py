"""Torch-free inference for the learned predictors.

The Robotarium portal does not provide PyTorch, but two of the submitted
experiments drive the robot with the diffusion and reduced-Trajectron++ planners.
This module re-implements their *inference* path in NumPy, including the map
encoder, GRU history encoder, transformer mixer and (for diffusion) the DDIM
sampler, so a bundle can embed the weights as a compressed base64 blob and run
without torch.

The implementations mirror ``construction_nav.predict.nets`` and
``construction_nav.predict.diffusion`` exactly; ``tests/test_numpy_infer.py``
checks numerical parity against the torch models. Torch is imported lazily, only
in the checkpoint-export helpers, so importing this module stays torch-free.
"""

from __future__ import annotations

import base64
import io
import json
import math
from dataclasses import dataclass

import numpy as np

from construction_nav import config as C
from construction_nav.data import KIND_TO_ID, ROBOT_KIND_ID, STATE_TO_ID
from construction_nav.perception import VIS_FEATURES, observation_visibility

ROBOT_STATE_ID = STATE_TO_ID["moving"]


@dataclass
class Forecast:
    """Mirror of :class:`construction_nav.predict.base.PredictorOutput`."""

    mean: np.ndarray
    samples: np.ndarray | None = None
    weights: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Primitive layers
# ---------------------------------------------------------------------------


def _linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    return x @ w.T + b


def _layernorm(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


_ERF = np.vectorize(math.erf)


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact GELU (``erf`` form), matching torch's default."""
    return (0.5 * x * (1.0 + _ERF(x / math.sqrt(2.0)))).astype(np.float32)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _conv2d(x: np.ndarray, w: np.ndarray, b: np.ndarray, pad: int = 1) -> np.ndarray:
    """Single-image ``conv2d``; ``x`` is ``(H, W, Cin)``, ``w`` ``(Cout, Cin, k, k)``."""
    kh, kw = w.shape[2:]
    xp = np.pad(x, ((pad, pad), (pad, pad), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(xp, (kh, kw), axis=(0, 1))
    return np.einsum("hwckl,ockl->hwo", windows, w, optimize=True) + b


def _maxpool2(x: np.ndarray) -> np.ndarray:
    h, w, c = x.shape
    return x.reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))


def _adaptive_avg_2(x: np.ndarray) -> np.ndarray:
    """``AdaptiveAvgPool2d(2)`` for an even-sized feature map."""
    h, w, c = x.shape
    return x.reshape(2, h // 2, 2, w // 2, c).mean(axis=(1, 3))


def _gru_seq(x: np.ndarray, w: dict, prefix: str, d: int) -> np.ndarray:
    """Run a torch ``nn.GRU`` over one sequence ``(T, 2)``; returns ``(d,)``."""
    w_ih = w[f"{prefix}.weight_ih_l0"]
    w_hh = w[f"{prefix}.weight_hh_l0"]
    b_ih = w[f"{prefix}.bias_ih_l0"]
    b_hh = w[f"{prefix}.bias_hh_l0"]
    h = np.zeros(d, dtype=np.float32)
    for xt in x:
        gi = w_ih @ xt + b_ih
        gh = w_hh @ h + b_hh
        r = _sigmoid(gi[:d] + gh[:d])
        z = _sigmoid(gi[d : 2 * d] + gh[d : 2 * d])
        n = np.tanh(gi[2 * d :] + r * gh[2 * d :])
        h = (1.0 - z) * n + z * h
    return h


def _map_encoder(patch: np.ndarray, w: dict, prefix: str, d: int) -> np.ndarray:
    x = patch[..., None].astype(np.float32)
    x = np.maximum(_conv2d(x, w[f"{prefix}.net.0.weight"], w[f"{prefix}.net.0.bias"]), 0.0)
    x = _maxpool2(x)
    x = np.maximum(_conv2d(x, w[f"{prefix}.net.3.weight"], w[f"{prefix}.net.3.bias"]), 0.0)
    x = _adaptive_avg_2(x)
    # torch flattens (C, H, W); the numpy feature map is (H, W, C).
    flat = x.transpose(2, 0, 1).reshape(-1)
    return _linear(flat, w[f"{prefix}.net.7.weight"], w[f"{prefix}.net.7.bias"])


def _encode_entities(
    w: dict,
    hist: np.ndarray,
    kind: np.ndarray,
    state: np.ndarray,
    map_patch: np.ndarray | None,
    vis: np.ndarray,
    d: int,
) -> np.ndarray:
    """``EntityEncoder.forward`` for one observation; returns ``(N, d)``."""
    n = hist.shape[0]
    encoded = np.stack(
        [_gru_seq(hist[i], w, "encoder.gru", d) for i in range(n)], axis=0
    )
    vel = hist[:, -1, :] - hist[:, -2, :]
    motion = np.concatenate([hist[:, -1, :], vel], axis=-1)
    h = encoded
    h = h + w["encoder.kind.weight"][kind]
    h = h + w["encoder.state.weight"][state]
    h = h + _linear(motion, w["encoder.motion.weight"], w["encoder.motion.bias"])
    h = h + _linear(vis, w["encoder.vis.weight"], w["encoder.vis.bias"])
    if map_patch is not None:
        h = h + np.stack(
            [_map_encoder(map_patch[i], w, "encoder.map", d) for i in range(n)], axis=0
        )
    return _layernorm(h, w["encoder.norm.weight"], w["encoder.norm.bias"])


def _attention(x: np.ndarray, w: dict, prefix: str, n_heads: int) -> np.ndarray:
    lead = x.shape[:-2]
    n, d = x.shape[-2:]
    xb = x.reshape(-1, n, d)
    proj = w[f"{prefix}.in_proj_weight"]
    bias = w[f"{prefix}.in_proj_bias"]
    qkv = xb @ proj.T + bias                      # (B, N, 3d)
    q, k, v = np.split(qkv, 3, axis=-1)
    hd = d // n_heads
    q = q.reshape(-1, n, n_heads, hd).transpose(0, 2, 1, 3)
    k = k.reshape(-1, n, n_heads, hd).transpose(0, 2, 1, 3)
    v = v.reshape(-1, n, n_heads, hd).transpose(0, 2, 1, 3)
    scores = q @ k.transpose(0, 1, 3, 2) / math.sqrt(hd)
    out = _softmax(scores, axis=-1) @ v            # (B, heads, N, hd)
    out = out.transpose(0, 2, 1, 3).reshape(-1, n, d)
    out = _linear(
        out,
        w[f"{prefix}.out_proj.weight"],
        w[f"{prefix}.out_proj.bias"],
    )
    return out.reshape(*lead, n, d)


def _transformer_layer(x: np.ndarray, w: dict, prefix: str, n_heads: int) -> np.ndarray:
    # norm_first=True: pre-norm attention, then pre-norm feed-forward.
    normed = _layernorm(x, w[f"{prefix}.norm1.weight"], w[f"{prefix}.norm1.bias"])
    x = x + _attention(normed, w, f"{prefix}.self_attn", n_heads)
    normed = _layernorm(x, w[f"{prefix}.norm2.weight"], w[f"{prefix}.norm2.bias"])
    hidden = _gelu(
        _linear(normed, w[f"{prefix}.linear1.weight"], w[f"{prefix}.linear1.bias"])
    )
    hidden = _linear(hidden, w[f"{prefix}.linear2.weight"], w[f"{prefix}.linear2.bias"])
    return x + hidden


def _mixer(x: np.ndarray, w: dict, n_layers: int, n_heads: int) -> np.ndarray:
    for i in range(n_layers):
        x = _transformer_layer(x, w, f"mixer.encoder.layers.{i}", n_heads)
    return x


# ---------------------------------------------------------------------------
# Observation -> arrays (mirrors predict.encode.obs_tensors without torch)
# ---------------------------------------------------------------------------


def obs_arrays(obs):
    hist = np.concatenate([obs.histories, obs.robot_history[None]], axis=0)
    hist = (hist / float(obs.arena)).astype(np.float32)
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
        [
            np.asarray(vis, dtype=np.float32).reshape(-1, VIS_FEATURES),
            np.zeros((1, VIS_FEATURES), dtype=np.float32),
        ],
        axis=0,
    )

    map_patch = None
    road_map = getattr(obs, "road_map", None)
    if road_map is not None and road_map.has_geometry:
        context = C.MAP_CONTEXT_FRAC * float(obs.arena)
        positions = np.concatenate([obs.agent_pos, obs.robot_pos[None]], axis=0)
        if len(obs.agent_theta):
            agent_head = np.stack(
                [np.cos(obs.agent_theta), np.sin(obs.agent_theta)], axis=-1
            )
        else:
            agent_head = np.zeros((0, 2))
        headings = np.concatenate(
            [agent_head, np.array([[np.cos(obs.robot_theta), np.sin(obs.robot_theta)]])],
            axis=0,
        )
        map_patch = np.stack(
            [
                road_map.patch(positions[k], headings[k], context, C.MAP_PATCH)
                for k in range(len(positions))
            ],
            axis=0,
        ).astype(np.float32)

    return hist, kind, state, map_patch, vis


def _cv_prior(hist: np.ndarray, horizon: int, dt: float) -> np.ndarray:
    vel = (hist[:, -1, :] - hist[:, -2, :]) / dt
    steps = np.arange(1, horizon + 1, dtype=np.float32) * dt
    return vel[:, None, :] * steps[None, :, None]


# ---------------------------------------------------------------------------
# Predictors
# ---------------------------------------------------------------------------


class NumpyPredictor:
    """Common weight/observation handling for the two exported models."""

    def __init__(self, weights: dict[str, np.ndarray], meta: dict) -> None:
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.meta = dict(meta)
        self.horizon = int(meta["horizon"])
        self.d_model = int(meta["d_model"])
        self.n_heads = int(meta.get("n_heads", 4))
        self.n_layers = int(meta.get("n_layers", 2))
        self.target_scale = float(meta["target_scale"])

    def _context(self, hist, kind, state, map_patch, vis):
        return _encode_entities(
            self.w, hist, kind, state, map_patch, vis, self.d_model
        )


class NumpyTrajectron(NumpyPredictor):
    """Reduced Trajectron++ (prior-mixture decoder)."""

    name = "trajectron++ (reduced, numpy)"

    def __init__(self, weights, meta) -> None:
        super().__init__(weights, meta)
        self.n_modes = int(meta["n_modes"])

    def predict(self, obs) -> Forecast:
        hist, kind, state, map_patch, vis = obs_arrays(obs)
        n = hist.shape[0]
        m = len(obs.agent_kind)
        ctx = self._context(hist, kind, state, map_patch, vis)      # (N, d)
        ctx = _mixer(ctx, self.w, self.n_layers, self.n_heads)      # (N, d)

        prior = _linear(
            _silu(
                _linear(
                    ctx,
                    self.w["prior_head.0.weight"],
                    self.w["prior_head.0.bias"],
                )
            ),
            self.w["prior_head.2.weight"],
            self.w["prior_head.2.bias"],
        )                                                           # (N, K)
        probs = _softmax(prior, axis=-1)

        k = self.n_modes
        z = np.broadcast_to(np.eye(k, dtype=np.float32)[None], (n, k, k))
        ctx_rep = np.broadcast_to(ctx[:, None, :], (n, k, self.d_model))
        inp = np.concatenate([ctx_rep, z], axis=-1)                 # (N, K, d+K)
        hidden = _silu(
            _linear(inp, self.w["decoder.0.weight"], self.w["decoder.0.bias"])
        )
        out = _linear(hidden, self.w["decoder.2.weight"], self.w["decoder.2.bias"])
        out = out.reshape(n, k, self.horizon, 5)
        mu = out[..., :2]                                           # (N, K, H, 2)

        pos0 = hist[:, -1, :]                                       # (N, 2)
        samples = mu * self.target_scale + pos0[:, None, None, :]
        samples = samples * float(obs.arena)

        agent_samples = samples[:m]                                 # (M, K, H, 2)
        weights = probs[:m]
        weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-9)
        mean = (agent_samples * weights[:, :, None, None]).sum(axis=1)
        return Forecast(mean=mean, samples=agent_samples, weights=weights)


class NumpyDiffusion(NumpyPredictor):
    """DDIM sampler over the residual-to-constant-velocity model."""

    name = "diffusion (numpy)"

    def __init__(self, weights, meta) -> None:
        super().__init__(weights, meta)
        self.n_samples = int(meta.get("n_samples", 6))
        self.sample_steps = int(meta.get("sample_steps", 10))
        self.n_steps = int(meta.get("diffusion_steps", 100))
        dt = float(meta.get("dt", C.DT))
        steps = np.arange(self.n_steps + 1, dtype=np.float64) / self.n_steps
        f = np.cos((steps + 0.008) / 1.008 * (math.pi / 2.0)) ** 2
        self.alpha_bar = np.clip(f / f[0], 1e-4, 0.9999)[1:].astype(np.float32)
        self.dt = dt
        self.rng = np.random.default_rng(int(meta.get("seed", 0)))

    def reseed(self, seed: int) -> None:
        """Reset the sampler RNG, so a trial is reproducible."""
        self.rng = np.random.default_rng(int(seed))

    def _step_embedding(self, t: np.ndarray) -> np.ndarray:
        h = _linear(
            t.reshape(-1, 1),
            self.w["step_emb.net.0.weight"],
            self.w["step_emb.net.0.bias"],
        )
        return _linear(
            _silu(h),
            self.w["step_emb.net.2.weight"],
            self.w["step_emb.net.2.bias"],
        )

    def predict(self, obs, noise: np.ndarray | None = None) -> Forecast:
        hist, kind, state, map_patch, vis = obs_arrays(obs)
        n = hist.shape[0]
        m = len(obs.agent_kind)
        k = self.n_samples

        cond = self._context(hist, kind, state, map_patch, vis)     # (N, d)
        if noise is None:
            noise = self.rng.standard_normal(
                (k, n, self.horizon * 2)
            ).astype(np.float32)
        x = np.asarray(noise, dtype=np.float32)
        assert x.shape == (k, n, self.horizon * 2), x.shape

        steps = np.linspace(self.n_steps - 1, 0, self.sample_steps).astype(int)
        for i, t in enumerate(steps):
            tb = np.full(k, float(t) / self.n_steps, dtype=np.float32)
            projected = _linear(
                x, self.w["future_proj.weight"], self.w["future_proj.bias"]
            )
            tokens = projected + cond[None] + self._step_embedding(tb)[:, None, :]
            tokens = _mixer(tokens, self.w, self.n_layers, self.n_heads)
            x0 = _linear(tokens, self.w["out.weight"], self.w["out.bias"])
            x0 = np.clip(x0, -10.0, 10.0)
            ab = self.alpha_bar[int(t)]
            if i < len(steps) - 1:
                ab_prev = self.alpha_bar[int(steps[i + 1])]
                eps = (x - math.sqrt(float(ab)) * x0) / math.sqrt(1.0 - float(ab))
                x = math.sqrt(float(ab_prev)) * x0 + math.sqrt(
                    1.0 - float(ab_prev)
                ) * eps
            else:
                x = x0

        samples = x.reshape(k, n, self.horizon, 2) * self.target_scale
        samples = samples + _cv_prior(hist, self.horizon, self.dt)[None]
        samples = samples + hist[:, -1, :][None, :, None, :]
        samples = samples * float(obs.arena)

        agent_samples = np.transpose(samples[:, :m], (1, 0, 2, 3))  # (M, K, H, 2)
        mean = agent_samples.mean(axis=1)
        weights = np.full((m, k), 1.0 / k, dtype=np.float32)
        return Forecast(mean=mean, samples=agent_samples, weights=weights)


# ---------------------------------------------------------------------------
# Weight export / import
# ---------------------------------------------------------------------------


def _export(path: str) -> tuple[dict[str, np.ndarray], dict]:
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"]
    weights = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in state.items()}
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return weights, meta


def blob_from_checkpoint(path: str, dtype=np.float16, prune: bool = True) -> str:
    """Serialise a checkpoint into a compressed base64 ``npz`` blob.

    ``dtype=np.float16`` halves the payload to ~1 MB; inference casts back to
    float32 and the resulting position error is millimetres at the miniature
    arena. ``prune`` drops the posterior-encoder weights, which inference never
    uses.
    """
    weights, meta = _export(path)
    drop = ("future_enc.", "post_head.")
    payload = {
        k: np.asarray(v, dtype=dtype)
        for k, v in weights.items()
        if not (prune and k.startswith(drop))
    }
    payload["__meta__"] = np.array(json.dumps(meta))
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **payload)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def from_blob(blob: str) -> NumpyPredictor:
    raw = base64.b64decode(blob.encode("ascii"))
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        meta = json.loads(str(archive["__meta__"]))
        weights = {k: archive[k] for k in archive.files if k != "__meta__"}
    if "n_modes" in meta:
        return NumpyTrajectron(weights, meta)
    return NumpyDiffusion(weights, meta)


def from_checkpoint(path: str) -> NumpyPredictor:
    """Local convenience (uses torch only to read the checkpoint)."""
    weights, meta = _export(path)
    if "n_modes" in meta:
        return NumpyTrajectron(weights, meta)
    return NumpyDiffusion(weights, meta)

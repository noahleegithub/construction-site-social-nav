"""Reduced Trajectron++ baseline (design Section 5).

An in-repo, CPU-sized re-implementation of the essential Trajectron++ ingredients:
a recurrent history encoder, a **discrete latent** (a categorical variable
modelling the interaction modes), and a decoder that emits a future trajectory per
mode. It is *joint* over the ``N = M + 1`` entities (agents + robot), like the
diffusion model: the transformer mixer shares context across entities, while each
entity carries its own categorical latent ``(N, K)``.

The deployed predictor is the prior mixture ``p(y|h) = sum_k p(z_k|h) p(y|h,z_k)``.
Training optimises that exact marginal likelihood over the ``K`` modes. The
posterior encoder ``q(z|history, future)`` is retained for an ablation, but is not
used for the deployed model: training on it leaks the future and leaves the
prior modes that ``predict`` actually uses uncalibrated. The Gaussian variance has
a floor so the NLL cannot be reduced by over-confidence alone.

It is deliberately much smaller than the published Trajectron++ (no graph
attention, no depthwise encoders): the point is a like-for-like multimodal
baseline against which the diffusion predictor is compared.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from construction_nav.data import Dataset
from construction_nav.data.dataset import make_loader
from construction_nav.env import Observation
from construction_nav.predict.base import Predictor, PredictorOutput
from construction_nav.predict.encode import obs_tensors
from construction_nav.predict.nets import EntityEncoder, JointMixer, warmup_cosine_lambda


class TrajectronModel(torch.nn.Module):
    """Joint encoder + discrete-CVAE latent + per-entity decoder."""

    def __init__(
        self,
        horizon: int,
        n_modes: int = 6,
        n_kinds: int = 3,
        n_states: int = 2,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 1,
        log_std_min: float = -1.0,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.n_modes = n_modes
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        #: Lower clamp on log sigma. A floor prevents the NLL from buying
        #: arbitrarily negative training values with an over-confident variance.
        self.log_std_min = float(log_std_min)
        #: Standard deviation used to normalise future displacements.
        self.target_scale = 1.0
        self.encoder = EntityEncoder(d_model, n_kinds, n_states)
        self.mixer = JointMixer(d_model, n_heads, n_layers)

        self.future_enc = torch.nn.Sequential(
            torch.nn.Linear(horizon * 2, d_model), torch.nn.SiLU(),
            torch.nn.Linear(d_model, d_model),
        )
        self.post_head = torch.nn.Linear(2 * d_model, n_modes)      # q(z | history, future)
        self.prior_head = torch.nn.Sequential(                         # p(z | history)
            torch.nn.Linear(d_model, d_model), torch.nn.SiLU(),
            torch.nn.Linear(d_model, n_modes),
        )
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(d_model + n_modes, 2 * d_model), torch.nn.SiLU(),
            torch.nn.Linear(2 * d_model, horizon * 5),
        )

    def context(
        self,
        hist: torch.Tensor,
        kind: torch.Tensor,
        state: torch.Tensor,
        map_patch: torch.Tensor | None = None,
        vis: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.mixer(self.encoder(hist, kind, state, map_patch, vis))  # (B, N, d)

    def posterior_logits(self, ctx: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        b, n, h, _ = future.shape
        fe = self.future_enc(future.reshape(b, n, h * 2))
        return self.post_head(torch.cat([ctx, fe], dim=-1))          # (B, N, K)

    def prior_logits(self, ctx: torch.Tensor) -> torch.Tensor:
        return self.prior_head(ctx)                                  # (B, N, K)

    def decode_dist(
        self, ctx: torch.Tensor, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode a bivariate Gaussian per future step.

        Returns ``(mu, log_std, rho)`` with shapes ``(..., H, 2)``,
        ``(..., H, 2)`` and ``(..., H)``. ``log_std`` is clamped to keep the
        NLL well-conditioned, and ``rho`` is squashed to ``(-1, 1)``.
        """
        b, n, d = ctx.shape
        extra = z.shape[2:-1]
        ctx = ctx.view(b, n, *([1] * len(extra)), d).expand(b, n, *extra, d)
        out = self.decoder(torch.cat([ctx, z], dim=-1))
        out = out.reshape(b, n, *extra, self.horizon, 5)
        mu = out[..., :2]
        log_std = out[..., 2:4].clamp(self.log_std_min, 1.0)
        rho = torch.tanh(out[..., 4])
        return mu, log_std, rho

    def decode(self, ctx: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Decode futures; returns the Gaussian mean ``(..., H, 2)``."""
        mu, _, _ = self.decode_dist(ctx, z)
        return mu

    @torch.no_grad()
    def decode_all_modes(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode every mode; returns ``(samples (B,N,K,H,2), probs (B,N,K))``."""
        b, n, d = ctx.shape
        k = self.n_modes
        z = torch.eye(k, device=ctx.device).view(1, 1, k, k).expand(b, n, k, k)
        samples = self.decode(ctx, z)
        probs = F.softmax(self.prior_logits(ctx), dim=-1)
        return samples, probs

    @torch.no_grad()
    def decode_all_modes_dist(
        self, ctx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode every mode with its Gaussian parameters and prior logits.

        Returns ``(mu (B,N,K,H,2), log_std, rho (B,N,K,H), log_prior (B,N,K))``.
        This is the test-time generative model: the marginal likelihood of a
        future integrates the modes with the *prior* probabilities.
        """
        b, n, d = ctx.shape
        k = self.n_modes
        z = torch.eye(k, device=ctx.device).view(1, 1, k, k).expand(b, n, k, k)
        mu, log_std, rho = self.decode_dist(ctx, z)
        log_prior = F.log_softmax(self.prior_logits(ctx), dim=-1)
        return mu, log_std, rho, log_prior


def _batch(batch: dict, device: str) -> tuple[torch.Tensor, ...]:
    return (
        batch["hist"].to(device),
        batch["kind"].to(device),
        batch["state"].to(device),
        batch["future"].to(device),
        batch["map"].to(device) if "map" in batch else None,
        batch["visibility"].to(device) if "visibility" in batch else None,
    )


def _delta_scale(data: Dataset) -> float:
    """Standard deviation of the future displacement over the training set."""
    hist = torch.as_tensor(data.hist, dtype=torch.float32)
    future = torch.as_tensor(data.future, dtype=torch.float32)
    delta = future - hist[:, :, -1:, :]
    return float(delta.std().clamp_min(1e-3))


def gaussian_nll_terms(
    target: torch.Tensor,
    mu: torch.Tensor,
    log_std: torch.Tensor,
    rho: torch.Tensor,
) -> torch.Tensor:
    """Per-step negative log-likelihood of a bivariate Gaussian.

    ``target``, ``mu`` and ``log_std`` are ``(..., H, 2)``; ``rho`` is
    ``(..., H)``. Returns ``(..., H)`` so a mixture can be marginalised over
    modes without averaging the per-step terms away.
    """
    sigma = log_std.exp().clamp_min(1e-3)
    z = (target - mu) / sigma
    rho = rho.clamp(-0.999, 0.999)
    one_minus = (1.0 - rho**2).clamp_min(1e-6)
    quad = (
        z[..., 0] ** 2
        - 2.0 * rho * z[..., 0] * z[..., 1]
        + z[..., 1] ** 2
    ) / one_minus
    return (
        0.5 * quad
        + log_std.sum(dim=-1)
        + 0.5 * torch.log(one_minus)
        + math.log(2.0 * math.pi)
    )


def gaussian_nll(
    target: torch.Tensor,
    mu: torch.Tensor,
    log_std: torch.Tensor,
    rho: torch.Tensor,
) -> torch.Tensor:
    """Negative log-likelihood of a bivariate Gaussian per future step."""
    return gaussian_nll_terms(target, mu, log_std, rho).mean()


def marginal_nll(
    target: torch.Tensor,
    mu: torch.Tensor,
    log_std: torch.Tensor,
    rho: torch.Tensor,
    log_prior: torch.Tensor,
) -> torch.Tensor:
    """Marginal NLL of the mixture, normalised per future step.

    ``target`` is ``(B,N,H,2)`` and the mode tensors are ``(B,N,K,H,2)``.
    Each mode's likelihood is the product over the horizon, so the log-likelihood
    is summed over ``H`` *before* the ``logsumexp`` over modes. Averaging the
    per-step marginal instead would model a mode switch at every step.
    """
    terms = gaussian_nll_terms(
        target[:, :, None], mu, log_std, rho
    )                                            # (B,N,K,H)
    log_lik = -terms.sum(dim=-1)                 # (B,N,K)
    log_mix = torch.logsumexp(log_prior + log_lik, dim=-1)  # (B,N)
    return (-log_mix).mean() / target.shape[2]


def best_of_k_ade(target: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """Best-of-K average displacement error in standardised target units.

    ``target`` is ``(B,N,H,2)`` and ``mu`` is ``(B,N,K,H,2)``.
    """
    dist = torch.linalg.norm(target[:, :, None, :, :] - mu, dim=-1)  # (B,N,K,H)
    return dist.mean(dim=-1).min(dim=-1).values.mean()


def train_trajectron(
    data: Dataset,
    val_data: Dataset | None = None,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 2e-3,
    n_modes: int = 6,
    seed: int = 0,
    device: str = "cpu",
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 2,
    patience: int = 6,
    warmup_frac: float = 0.05,
    log_std_min: float = -1.0,
    log=print,
) -> tuple[TrajectronModel, dict]:
    """Train the deployed prior mixture by exact marginal likelihood.

    The model is a discrete-latent multimodal predictor: the prior ``p(z|h)``
    supplies the mode weights and the decoder emits a Gaussian per mode. The
    test-time distribution is therefore the **marginal** over all ``K`` modes,
    so that is the training objective:

        -log sum_k p(z_k|h) prod_t N(y_t | mu_k, sigma_k)

    This replaces the posterior-only CVAE objective. The posterior encoder is
    retained in the class as an ablation hook, but it is not used here: training
    on ``q(z|history, future)`` leaks the future and leaves the prior modes the
    predictor actually deploys uncalibrated. ``sigma`` has a floor so the NLL
    cannot be bought with over-confidence.
    """
    torch.manual_seed(seed)
    model = TrajectronModel(
        horizon=data.horizon,
        n_modes=n_modes,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        log_std_min=log_std_min,
    ).to(device)
    scale = _delta_scale(data)
    model.target_scale = scale
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, warmup_cosine_lambda(epochs, warmup_frac)
    )
    loader = make_loader(data, batch_size=batch_size, shuffle=True, seed=seed)
    k = model.n_modes

    history: dict[str, list[float]] = {
        "train": [], "val": [], "val_ade_m": []
    }
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            hist, kind, state, future, map_patch, vis = _batch(batch, device)
            delta = (future - hist[:, :, -1:, :]) / scale
            ctx = model.context(hist, kind, state, map_patch, vis)
            b, n, _ = ctx.shape
            z = torch.eye(k, device=ctx.device).view(1, 1, k, k).expand(b, n, k, k)
            mu, log_std, rho = model.decode_dist(ctx, z)
            log_prior = F.log_softmax(model.prior_logits(ctx), dim=-1)
            loss = marginal_nll(delta, mu, log_std, rho, log_prior)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * hist.shape[0]
            count += hist.shape[0]
        history["train"].append(total / max(count, 1))
        if val_data is not None:
            value, ade_m = eval_trajectron_loss(
                model, val_data, device, target_scale=scale
            )
            history["val"].append(value)
            history["val_ade_m"].append(ade_m)
            if value < best_val - 1e-6:
                best_val = value
                best_state = {
                    key: tensor.detach().clone()
                    for key, tensor in model.state_dict().items()
                }
                stale = 0
            else:
                stale += 1
        if epoch == 1 or epoch % max(epochs // 8, 1) == 0 or epoch == epochs:
            msg = (
                f"epoch {epoch:3d}  train {history['train'][-1]:.4f}  "
                f"lr {opt.param_groups[0]['lr']:.2e}"
            )
            if history["val"]:
                msg += (
                    f"  val {history['val'][-1]:.4f}"
                    f"  val_ade {history['val_ade_m'][-1]:.3f} m"
                )
            log(msg)
        if val_data is not None and patience and stale >= patience:
            log(f"early stop at epoch {epoch} (best val {best_val:.4f})")
            break
        scheduler.step()

    if best_state is not None:
        model.load_state_dict(best_state)
    log(f"trajectron target scale: {scale:.4f}")
    return model, history


@torch.no_grad()
def eval_trajectron_loss(
    model: TrajectronModel,
    data: Dataset,
    device: str = "cpu",
    batch_size: int = 128,
    target_scale: float = 1.0,
) -> tuple[float, float]:
    """Return ``(marginal NLL per step, best-of-K ADE in metres)``.

    This is the model's actual test-time predictive distribution: every mode is
    evaluated and the prior supplies the mixture weights. The posterior is not
    used, so the validation number is not contaminated by the future.
    """
    model.eval()
    loader = make_loader(data, batch_size=batch_size, shuffle=False)
    total_nll, total_ade, count = 0.0, 0.0, 0
    for batch in loader:
        hist, kind, state, future, map_patch, vis = _batch(batch, device)
        delta = (future - hist[:, :, -1:, :]) / target_scale
        ctx = model.context(hist, kind, state, map_patch, vis)
        mu, log_std, rho, log_prior = model.decode_all_modes_dist(ctx)
        nll = marginal_nll(delta, mu, log_std, rho, log_prior)
        ade = best_of_k_ade(delta, mu) * target_scale * data.arena
        total_nll += float(nll) * hist.shape[0]
        total_ade += float(ade) * hist.shape[0]
        count += hist.shape[0]
    return total_nll / max(count, 1), total_ade / max(count, 1)


class TrajectronPredictor(Predictor):
    """Multimodal predictor backed by a trained :class:`TrajectronModel`."""

    multimodal = True

    def __init__(self, model: TrajectronModel, device: str = "cpu") -> None:
        super().__init__(horizon=model.horizon)
        self.model = model.to(device).eval()
        self.device = device

    def predict(self, obs: Observation) -> PredictorOutput:
        m = len(obs.agent_kind)
        hist, kind, state, map_patch, vis = obs_tensors(obs, device=self.device)
        with torch.no_grad():
            ctx = self.model.context(hist, kind, state, map_patch, vis)
            samples, probs = self.model.decode_all_modes(ctx)   # (1,N,K,H,2), (1,N,K)

        # Decoded futures are standardised displacements from the last observed
        # position; undo the scale before adding the anchor.
        pos0 = hist[:, :, -1, :]                                # (1, N, 2)
        samples = (
            samples * float(self.model.target_scale)
            + pos0[:, :, None, None, :]
        )

        arena = float(obs.arena)
        samples = samples[0].cpu().numpy() * arena              # (N, K, H, 2)
        probs = probs[0].cpu().numpy()                          # (N, K)

        agent_samples = samples[:m]                             # (M, K, H, 2)
        agent_weights = probs[:m]
        agent_weights = agent_weights / np.maximum(agent_weights.sum(axis=1, keepdims=True), 1e-9)
        mean = (agent_samples * agent_weights[:, :, None, None]).sum(axis=1)
        return PredictorOutput(mean=mean, samples=agent_samples, weights=agent_weights)

    @property
    def name(self) -> str:
        return "trajectron++ (reduced)"


def save_predictor(path: str | Path, predictor: TrajectronPredictor) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": predictor.model.state_dict(),
            "horizon": predictor.model.horizon,
            "n_modes": predictor.model.n_modes,
            "d_model": predictor.model.d_model,
            "n_heads": predictor.model.n_heads,
            "n_layers": predictor.model.n_layers,
            "log_std_min": predictor.model.log_std_min,
            "target_scale": predictor.model.target_scale,
        },
        path,
    )
    return path


def load_predictor(path: str | Path, device: str = "cpu") -> TrajectronPredictor:
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    model = TrajectronModel(
        horizon=int(ckpt["horizon"]),
        n_modes=int(ckpt["n_modes"]),
        d_model=int(ckpt.get("d_model", 64)),
        n_heads=int(ckpt.get("n_heads", 4)),
        n_layers=int(ckpt.get("n_layers", 1)),
        log_std_min=float(ckpt.get("log_std_min", -1.0)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.target_scale = float(ckpt.get("target_scale", 1.0))
    return TrajectronPredictor(model, device=device)

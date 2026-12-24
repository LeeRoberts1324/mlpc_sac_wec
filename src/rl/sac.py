"""Recurrent soft actor critic (GRU) and memoryless MLP policy modules.

Sanitized public release matching Section 3.3 and Table 2 of the JMSE manuscript:
  - Separate GRU(15 -> 128) + FC(128 -> 128, ReLU) encoders for actor and twin critics (Q1, Q2);
  - Actor output layer initialized with U(-0.003, 0.003), mean bias = 0, log_std bias = -1.35
    for MLPC-SAC (-1.00 for DC-SAC), centering initial exploration around pure damping (0.5 * I_max, 0);
  - Smooth L1 (Huber, beta = 5.0) critic loss, gradient clipping (max_norm = 5.0),
    adaptive entropy temperature clamped to [alpha_min, 1.0].
"""
from __future__ import annotations

import math
from copy import deepcopy
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F


class HistoryEncoder(nn.Module):
    """Causal single layer GRU encoding a (L_h x d_o) = (91 x 15) sealed housing history window."""

    def __init__(self, obs_dim: int = 15, hidden_dim: int = 128):
        super().__init__()
        self.gru = nn.GRU(obs_dim, hidden_dim, batch_first=True)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        _, hidden = self.gru(frames)
        return hidden[-1]


class SingleFrameEncoder(nn.Module):
    """Memoryless single frame baseline encoder (L_h = 1 ablation)."""

    def __init__(self, obs_dim: int = 15, hidden_dim: int = 128):
        super().__init__()
        self.layer = nn.Linear(obs_dim, hidden_dim)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return F.relu(self.layer(frames[:, -1, :]))


class Actor(nn.Module):
    """Squashed Gaussian SAC actor over causal history windows."""

    def __init__(
        self,
        obs_dim: int = 15,
        hidden_dim: int = 128,
        action_dim: int = 2,
        encoder_cls: type[nn.Module] = HistoryEncoder,
        initial_log_std: Optional[float] = None,
        output_bounds=(-0.003, 0.003), log_bounds=(-5., 2.),
    ):
        super().__init__()
        self.encoder = encoder_cls(obs_dim, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * action_dim),
        )
        self.log_bounds = log_bounds
        if initial_log_std is None:
            initial_log_std = -1.00 if action_dim == 1 else -1.35
        nn.init.uniform_(self.head[-1].weight, *output_bounds)
        with torch.no_grad():
            self.head[-1].bias[:action_dim].zero_()
            self.head[-1].bias[action_dim:].fill_(float(initial_log_std))

    def forward(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.head(self.encoder(frames)).chunk(2, dim=-1)
        return mean, log_std.clamp(*self.log_bounds)

    def sample(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self(frames)
        dist = Normal(mean, log_std.exp())
        latent = dist.rsample()
        log_jac = 2.0 * (math.log(2.0) - latent - F.softplus(-2.0 * latent))
        return latent.tanh(), (dist.log_prob(latent) - log_jac).sum(dim=-1, keepdim=True)

    def act(self, frames: np.ndarray, deterministic: bool = True) -> np.ndarray:
        dev = next(self.parameters()).device
        data = torch.as_tensor(frames, dtype=torch.float32, device=dev).unsqueeze(0)
        if deterministic:
            mean, _ = self(data)
            action = mean.tanh()
        else:
            action = self.sample(data)[0]
        return action.squeeze(0).detach().cpu().numpy()


Actor.act = torch.no_grad()(Actor.act)


class Critic(nn.Module):
    """Twin Q critic with an independent recurrent encoder."""

    def __init__(
        self,
        obs_dim: int = 15,
        hidden_dim: int = 128,
        action_dim: int = 2,
        encoder_cls: type[nn.Module] = HistoryEncoder,
    ):
        super().__init__()
        self.encoder = encoder_cls(obs_dim, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, frames: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat((self.encoder(frames), action), dim=-1))


class ReplayBuffer:
    """Fixed capacity circular replay buffer storing (L_h x d_o) causal windows."""

    def __init__(
        self,
        capacity: int = 80_000,
        history: int = 91,
        obs_dim: int = 15,
        action_dim: int = 2,
        seed: int = 0,
    ):
        self.rng = np.random.default_rng(seed)
        self.frames = np.empty((capacity, history, obs_dim), dtype=np.float32)
        self.next_frames = np.empty_like(self.frames)
        self.values = np.empty((capacity, action_dim + 2), dtype=np.float32)
        self.action_dim = action_dim
        self.index = 0
        self.size = 0

    def add(
        self,
        frames: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_frames: np.ndarray,
        terminated: bool,
    ) -> None:
        i = self.index
        self.frames[i] = frames
        self.next_frames[i] = next_frames
        self.values[i, : self.action_dim] = action
        self.values[i, -2] = float(reward)
        self.values[i, -1] = float(terminated)
        self.index = (i + 1) % len(self.values)
        self.size = min(self.size + 1, len(self.values))

    def sample(
        self, batch_size: int = 64, device: Optional[torch.device] = None
    ) -> Tuple[torch.Tensor, ...]:
        idx = self.rng.choice(self.size, size=batch_size, replace=False)
        a, r, d = torch.from_numpy(self.values[idx]).split([self.action_dim, 1, 1], dim=-1)
        f = torch.from_numpy(self.frames[idx])
        nf = torch.from_numpy(self.next_frames[idx])
        if device is not None and device.type != "cpu":
            return f.to(device), a.to(device), r.to(device), nf.to(device), d.to(device)
        return f, a, r, nf, d


class SoftActorCritic:
    """Soft actor critic trainer matching Table 2 hyperparameters."""

    def __init__(
        self,
        obs_dim: int = 15,
        action_dim: int = 2,
        hidden_dim: int = 128,
        lr: float = 3.0e-4,
        gamma: float = 0.995,
        tau: float = 0.005,
        alpha0: float = 0.05,
        alpha_min: float = 0.01,
        target_entropy: float = -1.0,
        memoryless: bool = False,
        device: str = "auto",
        alpha_max=1., beta=5., grad_clip=5., actor_options=None,
    ):
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.target_entropy = float(target_entropy)
        self.log_alpha_min = math.log(float(alpha_min))

        self.log_alpha_max = math.log(alpha_max)
        self.beta, self.grad_clip = beta, grad_clip
        enc = SingleFrameEncoder if memoryless else HistoryEncoder
        self.actor = Actor(obs_dim, hidden_dim, action_dim, enc, **(actor_options or {})).to(self.device)
        self.critics = nn.ModuleList(
            [Critic(obs_dim, hidden_dim, action_dim, enc) for _ in range(2)]
        ).to(self.device)
        self.targets = deepcopy(self.critics).requires_grad_(False)

        self.log_alpha = torch.tensor(
            math.log(float(alpha0)), dtype=torch.float32, device=self.device, requires_grad=True
        )
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

    def update_critics_only(self, batch):
        return self.update(batch, critics_only=True)

    def update(self, batch: Tuple[torch.Tensor, ...], critics_only=False) -> Dict[str, float]:
        frames, action, reward, next_frames, terminated = batch
        alpha = self.log_alpha.detach().exp()

        with torch.no_grad():
            a_next, logp_next = self.actor.sample(next_frames)
            q_next = torch.minimum(*(q(next_frames, a_next) for q in self.targets))
            target = reward + self.gamma * (1.0 - terminated) * (q_next - alpha * logp_next)

        loss_q = sum(F.smooth_l1_loss(q(frames, action), target, beta=self.beta) for q in self.critics)
        self.critic_opt.zero_grad()
        loss_q.backward()
        nn.utils.clip_grad_norm_(self.critics.parameters(), max_norm=self.grad_clip)
        self.critic_opt.step()
        if critics_only:
            with torch.no_grad():
                for tp, q in zip(self.targets.parameters(), self.critics.parameters()):
                    tp.lerp_(q, self.tau)
            return {"critic_loss": loss_q.item()}

        self.critics.requires_grad_(False)
        try:
            a_pi, logp_pi = self.actor.sample(frames)
            loss_pi = (alpha * logp_pi - torch.minimum(*(q(frames, a_pi) for q in self.critics))).mean()
            self.actor_opt.zero_grad()
            loss_pi.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=self.grad_clip)
            self.actor_opt.step()
        finally:
            self.critics.requires_grad_(True)

        loss_alpha = -(self.log_alpha * (logp_pi.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        loss_alpha.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            self.log_alpha.clamp_(self.log_alpha_min, self.log_alpha_max)
            for tp, p in zip(self.targets.parameters(), self.critics.parameters()):
                tp.lerp_(p, self.tau)

        return {
            "critic_loss": float(loss_q.item()),
            "actor_loss": float(loss_pi.item()),
            "alpha": float(self.log_alpha.exp().item()),
        }

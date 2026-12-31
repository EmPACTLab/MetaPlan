"""Metacognitive Value Model (MVM): is revising the plan worth its computation?

At a level-1 check, the MVM predicts the cost ``U_p`` that remains if the
planner revises the first ``p`` of the ``n`` remaining actions, for every
``p = 1..n``. The cost ``U_0`` of keeping the plan is known from the world
model's own rollout. The decision minimizes ``U / cost_ref + lam * effort``,
where keeping has zero effort.

All latents are in the level-2 space, where the level-1 planner measures its
cost.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

EPS = 1e-3


def option_features(n: int, device=None) -> torch.Tensor:
    """(n, 2 + 2n) features of the options "revise the first p of n actions".

    The last ``n`` columns encode the number of remaining actions. MetaPlan
    checks a plan at a fixed point, so they are constant.
    """
    p = torch.arange(1, n + 1, device=device).float().unsqueeze(1)
    remaining = torch.zeros(n, n, device=device)
    remaining[:, -1] = 1.0
    return torch.cat([p / n, p / n, torch.eye(n, device=device), remaining], 1)


def log_distances(
    z_now: torch.Tensor,
    target: torch.Tensor,
    z_end: torch.Tensor,
    keep_cost: torch.Tensor,
) -> torch.Tensor:
    """(N, 4) log distances between the current, target and imagined states."""

    def log_sq_dist(a, b):
        return ((a - b) ** 2).sum(-1).clamp_min(EPS).log()

    return torch.stack(
        [
            keep_cost.clamp_min(EPS).log(),
            log_sq_dist(z_now, target),
            log_sq_dist(z_now, z_end),
            (z_now - target).norm(dim=-1).clamp_min(EPS).log(),
        ],
        1,
    )


class MVMNet(nn.Module):
    """MLP that predicts ``log U_p - log U_0`` for one option per row."""

    def __init__(
        self,
        latent_dim: int,
        num_actions: int,
        action_dim: int,
        hidden_dim: int = 512,
        depth: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        width = 4 * latent_dim + num_actions * action_dim + 4
        width += 2 + 2 * num_actions
        layers: list[nn.Module] = [nn.LayerNorm(width)]
        for _ in range(depth):
            layers += [
                nn.Linear(width, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            width = hidden_dim
        self.net = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, z_now, target, z_end, plan, distances, options):
        x = [z_now, target, z_end, target - z_end, plan, distances, options]
        return self.net(torch.cat(x, 1))[:, 0]


class MVM:
    """A trained MVM together with the constants of its decision rule.

    ``config`` holds the network sizes (``latent_dim``, ``num_actions``,
    ``action_dim``) and the constants measured on the training data:
    ``cost_ref`` (median cost of keeping), ``iterations`` (mean solver
    iterations of each option), ``candidates_per_action`` and ``effort_ref``
    (effort of revising the whole plan).
    """

    def __init__(self, config: dict, state_dict: dict, device='cpu'):
        self.config = config
        self.num_actions = int(config['num_actions'])
        self.cost_ref = float(config['cost_ref'])
        self.candidates_per_action = int(config['candidates_per_action'])
        self.net = MVMNet(
            int(config['latent_dim']),
            self.num_actions,
            int(config['action_dim']),
        )
        self.net.load_state_dict(state_dict)
        self.net.to(device).eval()
        p = torch.arange(1, self.num_actions + 1, device=device).float()
        iterations = torch.tensor(config['iterations'], device=device)
        self.effort = (
            iterations
            * self.candidates_per_action
            * p
            * self.num_actions
            / float(config['effort_ref'])
        )
        self._options = option_features(self.num_actions, device)

    @classmethod
    def load(cls, path: str | Path, device='cpu') -> MVM:
        saved = torch.load(path, map_location='cpu', weights_only=True)
        return cls(saved['config'], saved['state_dict'], device)

    def save(self, path: str | Path) -> None:
        state = {k: v.cpu() for k, v in self.net.state_dict().items()}
        torch.save({'config': self.config, 'state_dict': state}, path)

    def num_candidates(self, p: int) -> int:
        """Candidates used to revise ``p`` actions."""
        return self.candidates_per_action * p

    @torch.no_grad()
    def predict(self, z_now, target, z_end, plan) -> tuple[float, torch.Tensor]:
        """Return ``U_0`` and the predicted ``U_p`` for ``p = 1..n``.

        ``z_now``, ``target`` and ``z_end`` (the imagined end of the current
        plan) have shape (1, latent_dim); ``plan`` holds the remaining
        normalized actions, shape (1, num_actions * action_dim).
        """
        keep_cost = ((z_end - target) ** 2).sum(-1)
        distances = log_distances(z_now, target, z_end, keep_cost)
        n = self.num_actions
        rows = [
            x.expand(n, -1) for x in (z_now, target, z_end, plan, distances)
        ]
        log_ratio = self.net(*rows, self._options)
        costs = (keep_cost + EPS) * log_ratio.exp() - EPS
        return float(keep_cost), costs

    def choose(self, keep_cost: float, costs: torch.Tensor, lam: float) -> int:
        """Number of leading actions to revise; 0 keeps the plan."""
        objective = costs / self.cost_ref + lam * self.effort
        best = int(objective.argmin())
        if keep_cost / self.cost_ref <= float(objective[best]):
            return 0
        return best + 1

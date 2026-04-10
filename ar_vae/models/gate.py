"""Monotonic soft gate via cumulative sigmoid product."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MonotonicGate(nn.Module):
    """g_t = prod_{i<=t} sigmoid(alpha_i), so g_1 >= g_2 >= ... >= g_T.

    The cumulative product is implemented in log-space for numerical stability
    and healthier gradients at large t:
        g_t = exp(cumsum_{i<=t} log_sigmoid(alpha_i))
    This is mathematically identical to ``cumprod(sigmoid(alpha))`` but avoids
    the vanishing-gradient issue that can bite training later.
    """

    def __init__(self, dim: int, init_bias: float = 2.0, log_space: bool = True) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, 1)
        self.log_space = log_space
        # Initial sigmoid(alpha) ≈ 0.88 -> g_1 ≈ 0.88, g_32 ≈ 0.017.
        nn.init.constant_(self.proj.bias, init_bias)
        nn.init.normal_(self.proj.weight, std=0.02)

    def forward(self, latent_hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        latent_hidden: (B, T, D)
        returns:
            gates:  (B, T) — monotonically non-increasing in T
            alphas: (B, T) — raw logits (for logging / diagnostics)
        """
        alphas = self.proj(latent_hidden).squeeze(-1)  # (B, T)
        if self.log_space:
            log_sig = F.logsigmoid(alphas)             # (B, T), all <= 0
            gates = torch.exp(torch.cumsum(log_sig, dim=1))
        else:
            sigmoids = torch.sigmoid(alphas)
            gates = torch.cumprod(sigmoids, dim=1)
        return gates, alphas

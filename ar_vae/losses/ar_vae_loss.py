"""Rate-Distortion Lagrangian loss for AR-VAE (Variant I).

    L(theta) = E_x[ D(x, x_hat) ] + lam * E_x[ sum_t g_t(x) ]

    D(x, x_hat) = L1(x, x_hat) + lpips_weight * LPIPS(x, x_hat)

``lam`` is the Shannon rate-distortion slope: the marginal distortion
reduction required to justify one extra token. It is the *only* knob that
trades quality against length. A larger ``lam`` shortens codes; a smaller
``lam`` lengthens them.

Per-sample adaptivity is built in: the length penalty is applied through
``effective_length.mean()``, which backs through each sample's own gate
values. Complex images that gain more from additional tokens naturally
extend; simple images shrink. No diversity bonus is needed.

There is no dual variable, no quadratic augmentation, no matryoshka term,
no diversity prior. The loss is lower-bounded by zero, which guarantees
the optimiser cannot drift to pathological (total -> -inf) regimes.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .perceptual import PerceptualLoss


class ARVAELoss(nn.Module):
    """Rate-Distortion Lagrangian: distortion + lam * expected code length."""

    def __init__(
        self,
        lam: float = 0.1,
        lpips_weight: float = 1.0,
        perceptual: PerceptualLoss | None = None,
        lpips_net: str = "vgg",
        strict_lpips: bool = True,
    ) -> None:
        super().__init__()
        self.lam = float(lam)
        self.lpips_weight = float(lpips_weight)

        if perceptual is None and self.lpips_weight > 0.0:
            perceptual = PerceptualLoss(net=lpips_net, strict=strict_lpips)
        self.perceptual = perceptual

    # ------------------------------------------------------------------- api
    def forward(
        self,
        model: nn.Module,
        x: torch.Tensor,
        train: bool = True,  # kept for API compat; no internal state to update
    ) -> dict[str, Any]:
        del train  # no dual variable; nothing train-only to do

        out = model(x)
        x_hat = out["x_hat"]

        l1 = F.l1_loss(x_hat, x)
        lpips_val = self._perceptual_value(x_hat, x)
        distortion = l1 + self.lpips_weight * lpips_val

        # Expected code length per sample; batch mean gives the same
        # gradient direction as per-sample sum-then-mean but lets us stay in
        # the standard "mean loss per batch" convention.
        avg_length = out["effective_length"].mean()
        rate_penalty = self.lam * avg_length

        total = distortion + rate_penalty

        return {
            "total": total,
            "distortion": distortion.detach(),
            "l1": l1.detach(),
            "lpips": lpips_val.detach(),
            "avg_length": avg_length.detach(),
            "rate_penalty": rate_penalty.detach(),
            "lam": torch.tensor(self.lam, device=x.device),
            # Pass-through so TB logger / callers can pull gates, x_hat etc.
            # without doing a second forward pass.
            "model_out": out,
        }

    def _perceptual_value(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.lpips_weight <= 0.0 or self.perceptual is None:
            return pred.new_zeros(())
        return self.perceptual(pred, target).mean()

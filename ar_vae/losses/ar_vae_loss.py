"""Total AR-VAE loss + Lagrangian beta + Matryoshka auxiliary loss."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .perceptual import PerceptualLoss


class ARVAELoss(nn.Module):
    """Composite loss with Augmented Lagrangian length control.

    L = L1(x, x_hat)
        + lpips_weight * LPIPS(x, x_hat)
        + matryoshka_weight * [L1_k + lpips_weight * LPIPS_k]
        + beta * (avg_length - target_length)
        + (quadratic_weight / 2) * (avg_length - target_length)^2
        - diversity_weight * Var(effective_length)

    The quadratic penalty (ρ/2 term) provides gradient signal from step 1
    regardless of beta, solving the cold-start problem where beta stays at 0
    when avg_length <= target_length.  Beta is still updated via projected
    dual ascent for asymptotic exactness (standard Augmented Lagrangian /
    Method of Multipliers).

    The diversity term (-λ_div · Var) encourages different images to use
    different effective lengths. Without it, the batch-mean length penalty
    applies identical gradient to every sample, causing all images to
    converge to the same length regardless of complexity (gate_std → 0).

    beta update rule (train only):

        beta <- clip(beta + beta_lr * (avg_length - target_length), 0, beta_max)
    """

    def __init__(
        self,
        target_length: float = 8.0,
        lpips_weight: float = 1.0,
        beta_init: float = 0.0,
        beta_lr: float = 0.01,
        beta_max: float = 10.0,
        matryoshka_weight: float = 0.5,
        max_latent_len: int = 32,
        quadratic_weight: float = 0.1,
        diversity_weight: float = 0.0,
        perceptual: PerceptualLoss | None = None,
        lpips_net: str = "vgg",
        strict_lpips: bool = True,
    ) -> None:
        super().__init__()
        self.target_length = float(target_length)
        self.lpips_weight = float(lpips_weight)
        self.beta_lr = float(beta_lr)
        self.beta_max = float(beta_max)
        self.matryoshka_weight = float(matryoshka_weight)
        self.max_latent_len = int(max_latent_len)
        self.quadratic_weight = float(quadratic_weight)
        self.diversity_weight = float(diversity_weight)

        if perceptual is None and self.lpips_weight > 0.0:
            perceptual = PerceptualLoss(net=lpips_net, strict=strict_lpips)
        self.perceptual = perceptual

        # Dual variable — a buffer so it moves with .to(device) and checkpoints.
        self.register_buffer("beta", torch.tensor(float(beta_init)))

    # ------------------------------------------------------------------- api
    def forward(
        self,
        model: nn.Module,
        x: torch.Tensor,
        train: bool = True,
    ) -> dict[str, Any]:
        # ------ main forward -------------------------------------------------
        out = model(x)
        x_hat = out["x_hat"]
        l1 = F.l1_loss(x_hat, x)
        lpips_main = self._perceptual_value(x_hat, x)
        recon_main = l1 + self.lpips_weight * lpips_main

        # ------ matryoshka auxiliary (random prefix) -------------------------
        # Sample k near the effective length range so every step gives useful
        # signal.  With target_length=3.5 and the old Uniform{1..31} sampling,
        # ~87% of k values fell above the gate-active zone and produced a
        # near-duplicate of recon_main (wasted decoder forward, zero learning
        # signal for information priority).  Capping at 2*target concentrates
        # every sample in the meaningful region.
        k_max = max(2, min(int(2 * self.target_length) + 1, self.max_latent_len))
        k = int(torch.randint(1, k_max, (1,)).item())
        # Reuse the main forward's z_tilde: the encoder and mixed-attention
        # stack are deterministic in x, so re-running them just to truncate
        # latents doubles training wall-clock for no reason. We decode a
        # masked copy of z_tilde directly — this keeps the Matryoshka signal
        # on the same z_t values the main loss sees, which is actually what
        # the spec means by "前缀重建".
        z_tilde_k = out["z_tilde"].clone()
        if k < z_tilde_k.shape[1]:
            z_tilde_k[:, k:] = 0.0
        x_hat_k = model.decoder(z_tilde_k)
        l1_k = F.l1_loss(x_hat_k, x)
        lpips_k = self._perceptual_value(x_hat_k, x)
        recon_matryoshka = l1_k + self.lpips_weight * lpips_k

        # ------ length penalty (Augmented Lagrangian) --------------------------
        avg_length = out["effective_length"].mean()
        length_dev = avg_length - self.target_length

        # Linear term: standard Lagrangian dual variable.
        beta_now = self.beta.detach().clone()
        length_penalty_linear = beta_now * length_dev

        # Quadratic term (ρ/2 * deviation²): provides gradient from step 1
        # regardless of beta. This is the "augmented" part of ALM — it makes
        # the sub-problem better conditioned and ensures the length constraint
        # is never invisible to the optimiser.
        length_penalty_quad = 0.5 * self.quadratic_weight * length_dev ** 2

        length_penalty = length_penalty_linear + length_penalty_quad

        # ------ length diversity bonus -----------------------------------------
        # Encourage different images to use different effective lengths.
        # ∂(-Var)/∂L_i = -2(L_i - mean) / B  pushes each sample AWAY from the
        # batch mean: samples with naturally longer length grow longer, shorter
        # ones shrink.  The reconstruction loss provides the natural brake
        # (simple images can afford shorter lengths; complex images need more).
        length_var = out["effective_length"].var()
        length_diversity = -self.diversity_weight * length_var

        total = (recon_main
                 + self.matryoshka_weight * recon_matryoshka
                 + length_penalty
                 + length_diversity)

        # ------ dual variable update (train only) ----------------------------
        if train:
            with torch.no_grad():
                delta = avg_length.detach() - self.target_length
                self.beta.add_(self.beta_lr * delta)
                self.beta.clamp_(0.0, self.beta_max)

        return {
            "total": total,
            "recon_main": recon_main.detach(),
            "recon_matryoshka": recon_matryoshka.detach(),
            "l1": l1.detach(),
            "lpips": lpips_main.detach(),
            "avg_length": avg_length.detach(),
            "beta": self.beta.detach().clone(),
            "length_penalty": length_penalty.detach(),
            "length_penalty_quad": length_penalty_quad.detach(),
            "length_diversity": length_diversity.detach(),
            "length_var": length_var.detach(),
            "matryoshka_k": torch.tensor(k, device=x.device),
            # Pass through the main forward output so callers (e.g. the TB
            # logger) can read gate / x_hat without an extra forward pass.
            "model_out": out,
        }

    def _perceptual_value(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.lpips_weight <= 0.0 or self.perceptual is None:
            return pred.new_zeros(())
        return self.perceptual(pred, target).mean()

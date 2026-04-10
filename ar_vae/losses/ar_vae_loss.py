"""Total AR-VAE loss + Lagrangian beta + Matryoshka auxiliary loss."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .perceptual import PerceptualLoss


class ARVAELoss(nn.Module):
    """Composite loss as specified in CLAUDE.md.

    L = L1(x, x_hat)
        + lpips_weight * LPIPS(x, x_hat)
        + matryoshka_weight * [L1_k + lpips_weight * LPIPS_k]
        + beta * (avg_length - target_length)

    beta is a dual variable updated *outside* the computation graph via
    projected gradient ascent whenever ``train=True``:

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

        if perceptual is None:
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
        lpips_main = self.perceptual(x_hat, x).mean()
        recon_main = l1 + self.lpips_weight * lpips_main

        # ------ matryoshka auxiliary (random prefix) -------------------------
        # k ~ Uniform{1, ..., max_latent_len} inclusive on both ends, per spec.
        # torch.randint's upper bound is exclusive so we pass max_latent_len+1.
        k = int(torch.randint(1, self.max_latent_len + 1, (1,)).item())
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
        lpips_k = self.perceptual(x_hat_k, x).mean()
        recon_matryoshka = l1_k + self.lpips_weight * lpips_k

        # ------ length penalty with current beta -----------------------------
        avg_length = out["effective_length"].mean()
        # Use the *current* dual variable; no grad flows through beta itself.
        # Clone so the later in-place update of ``self.beta`` does not
        # invalidate the autograd graph.
        # Note: the penalty is symmetric (can go negative when avg < target),
        # per CLAUDE.md §数学公式. Combined with beta >= 0 and the projected
        # dual ascent below, this is a textbook Lagrangian. If in practice we
        # see β oscillation, consider switching to `torch.relu(avg - target)`.
        beta_now = self.beta.detach().clone()
        length_penalty = beta_now * (avg_length - self.target_length)

        total = recon_main + self.matryoshka_weight * recon_matryoshka + length_penalty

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
            "matryoshka_k": torch.tensor(k, device=x.device),
            # Pass through the main forward output so callers (e.g. the TB
            # logger) can read gate / x_hat without an extra forward pass.
            "model_out": out,
        }

"""AR-VAE loss: distortion + Matryoshka + Lagrangian length control.

L(theta) = D(x, x_hat)
         + w_M * E_k[ D(x, Decode(z_tilde[:k])) ]
         + beta * (avg_length - target_length)

D(x, x_hat) = L1 + lpips_weight * LPIPS

Dual ascent on beta (train only, no grad):
    beta <- clip(beta + beta_lr * (avg_length - target_length), 0, beta_max)

Rationale (see project design discussion):
 * Matryoshka forces the decoder to use every prefix — this is what prevents
   the cold-start gate collapse we saw with a pure fixed-lambda formulation:
   without it, the rate penalty has a clean negative gradient on alpha while
   the distortion gradient through the gate is ~0 at random init, so the
   optimiser closes every gate in ~100 steps.
 * Lagrangian beta, starting at 0 and growing via dual ascent, picks the
   R-D operating point without hand-tuning lambda. While avg_length <
   target_length, beta stays at 0 and decoder gets unconstrained learning
   time — another independent anti-collapse mechanism.
 * No quadratic augmentation, no diversity bonus: Matryoshka handles anti-
   collapse, per-sample gates handle per-sample adaptivity. Both were
   redundant add-ons that complicated the loss landscape.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .perceptual import PerceptualLoss


class ARVAELoss(nn.Module):
    def __init__(
        self,
        target_length: float = 8.0,
        lpips_weight: float = 1.0,
        beta_init: float = 0.0,
        beta_lr: float = 0.01,
        beta_max: float = 10.0,
        matryoshka_weight: float = 0.5,
        max_latent_len: int = 32,
        gate_warmup_steps: int = 2000,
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
        self.gate_warmup_steps = int(gate_warmup_steps)

        if perceptual is None and self.lpips_weight > 0.0:
            perceptual = PerceptualLoss(net=lpips_net, strict=strict_lpips)
        self.perceptual = perceptual

        self.register_buffer("beta", torch.tensor(float(beta_init)))

    def forward(
        self,
        model: nn.Module,
        x: torch.Tensor,
        train: bool = True,
        step: int | None = None,
    ) -> dict[str, Any]:
        # Gate warm-up: for the first gate_warmup_steps, bypass the gate so
        # the decoder learns to actually depend on z. Without this, the
        # decoder finds a degenerate "mean image" reconstruction that does
        # not need z, and the gate collapses to zero within ~100 steps.
        in_warmup = (
            step is not None
            and self.gate_warmup_steps > 0
            and step < self.gate_warmup_steps
        )
        out = model(x, use_gate=not in_warmup)
        x_hat = out["x_hat"]
        l1 = F.l1_loss(x_hat, x)
        lpips_val = self._perceptual_value(x_hat, x)
        distortion = l1 + self.lpips_weight * lpips_val

        # Matryoshka: sample k concentrated around the target length so every
        # draw lands in the gate-active zone. Cap at 2*target+1 to avoid the
        # "k always larger than any live gate" failure mode where the aux
        # loss degenerates to a copy of the main loss.
        k_max = max(2, min(int(2 * self.target_length) + 1, self.max_latent_len))
        k = int(torch.randint(1, k_max, (1,)).item())
        # During warm-up, truncate raw z (matches the gate-bypassed main path
        # so the decoder learns prefix semantics on the same distribution).
        # After warm-up, truncate z_tilde so the truncation and gate act on
        # the same tensor and gradients flow to the gate at positions <k.
        z_src = out["z"] if in_warmup else out["z_tilde"]
        z_k = z_src.clone()
        if k < z_k.shape[1]:
            z_k[:, k:] = 0.0
        x_hat_k = model.decoder(z_k)
        l1_k = F.l1_loss(x_hat_k, x)
        lpips_k_val = self._perceptual_value(x_hat_k, x)
        distortion_k = l1_k + self.lpips_weight * lpips_k_val

        # Lagrangian length penalty. beta is detached in forward — it is a
        # dual variable, not a learnable parameter. During warm-up, the gate
        # is bypassed so avg_length is meaningless for shaping gate behaviour;
        # we zero the penalty and freeze beta so the dual variable does not
        # drift from its (uninformative) warm-up statistics.
        avg_length = out["effective_length"].mean()
        length_dev = avg_length - self.target_length
        if in_warmup:
            length_penalty = avg_length.new_zeros(())
        else:
            # Clone beta: detach() alone would still share storage with the buffer,
            # and the in-place update below (self.beta.add_) would bump the
            # version counter and make autograd reject the backward pass.
            beta_now = self.beta.detach().clone()
            length_penalty = beta_now * length_dev

        total = (
            distortion
            + self.matryoshka_weight * distortion_k
            + length_penalty
        )

        if train and not in_warmup:
            with torch.no_grad():
                self.beta.add_(self.beta_lr * length_dev.detach())
                self.beta.clamp_(0.0, self.beta_max)

        return {
            "total": total,
            "distortion": distortion.detach(),
            "distortion_matryoshka": distortion_k.detach(),
            "l1": l1.detach(),
            "lpips": lpips_val.detach(),
            "l1_matryoshka": l1_k.detach(),
            "lpips_matryoshka": lpips_k_val.detach(),
            "avg_length": avg_length.detach(),
            "length_dev": length_dev.detach(),
            "length_penalty": length_penalty.detach(),
            "beta": self.beta.detach().clone(),
            "matryoshka_k": torch.tensor(k, device=x.device),
            "target_length": torch.tensor(self.target_length, device=x.device),
            "in_warmup": torch.tensor(1.0 if in_warmup else 0.0, device=x.device),
            "model_out": out,
        }

    def _perceptual_value(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.lpips_weight <= 0.0 or self.perceptual is None:
            return pred.new_zeros(())
        return self.perceptual(pred, target).mean()

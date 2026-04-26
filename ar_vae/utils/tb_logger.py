"""TensorBoard logger for AR-VAE training.

Tracks every metric the project's diagnostics rely on:

  - scalars: every 0-d tensor in the ``ARVAELoss`` output (total, l1, lpips,
    distortion[_matryoshka], avg_length, length_dev, length_penalty, beta,
    matryoshka_k, target_length, in_warmup, ...) plus lr, gate_std, gate_mean
  - histogram: per-position gate value distribution (the "gate_distribution"
    bar chart from CLAUDE.md's diagnostics list)
  - images: a small grid of (target, reconstruction) pairs at a fixed sample
    interval, so we can visually inspect progress without stopping training
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.tensorboard import SummaryWriter

from ..losses.perceptual import imagenet_denormalize_to_unit


class TensorBoardLogger:
    """Thin wrapper around ``SummaryWriter`` with AR-VAE-specific helpers.

    Use ``log_step`` to push the metrics dict that ``ARVAELoss`` returns. The
    method also derives gate statistics from the model output dict (``gates``)
    so that all relevant signals land in TB without the training loop having
    to know which key goes where.
    """

    def __init__(self, log_dir: str | Path, flush_secs: int = 30) -> None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(log_dir), flush_secs=flush_secs)
        self.log_dir = log_dir

    # ----------------------------------------------------------------- core
    def log_scalar(self, tag: str, value: float | torch.Tensor, step: int) -> None:
        if isinstance(value, torch.Tensor):
            value = float(value.detach().item())
        self.writer.add_scalar(tag, value, step)

    def log_scalars(self, tag_value_dict: dict[str, Any], step: int, prefix: str = "") -> None:
        for tag, value in tag_value_dict.items():
            full_tag = f"{prefix}{tag}" if prefix else tag
            self.log_scalar(full_tag, value, step)

    def log_histogram(self, tag: str, values: torch.Tensor, step: int) -> None:
        self.writer.add_histogram(tag, values.detach().float().cpu(), step)

    def log_image_grid(
        self,
        tag: str,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        step: int,
        max_images: int = 8,
    ) -> None:
        """Log paired (target, reconstruction) images as one grid.

        Inputs are ImageNet-normalised; we map them to [0, 1] for display.
        """
        from torchvision.utils import make_grid

        n = min(max_images, x.shape[0])
        x = x[:n].detach()
        x_hat = x_hat[:n].detach()
        # Use the same de-normalisation pipeline as the perceptual loss, then
        # remap [-1, 1] -> [0, 1] for the image grid.
        x_disp = (imagenet_denormalize_to_unit(x) + 1.0) / 2.0
        x_hat_disp = (imagenet_denormalize_to_unit(x_hat) + 1.0) / 2.0
        # Interleave: target, recon, target, recon, ...
        interleaved = torch.stack([x_disp, x_hat_disp], dim=1).reshape(
            2 * n, *x_disp.shape[1:]
        )
        grid = make_grid(interleaved.clamp(0, 1).cpu(), nrow=2)
        self.writer.add_image(tag, grid, step)

    # -------------------------------------------------------- AR-VAE shortcut
    def log_step(
        self,
        step: int,
        loss_metrics: dict[str, Any],
        model_out: Optional[dict[str, torch.Tensor]] = None,
        lr: Optional[float] = None,
        prefix: str = "train/",
    ) -> None:
        """Log a full training step.

        ``loss_metrics`` is the dict returned by ``ARVAELoss.forward``.
        ``model_out`` is the dict returned by ``ARVAE.forward`` — if given,
        gate statistics and the gate histogram are logged too.

        Every 0-d tensor in ``loss_metrics`` is logged as a scalar under
        ``{prefix}{key}``. The dynamic loop replaced an earlier hand-written
        whitelist that silently dropped metrics whenever ``ARVAELoss``
        renamed its outputs (most recently the rename of ``rate_penalty``/
        ``lam`` to ``length_penalty``/``beta``).
        """
        for k, v in loss_metrics.items():
            if not isinstance(v, torch.Tensor):
                continue  # nested dict (model_out), python primitives, etc.
            if v.dim() != 0:
                continue  # tensors with shape — not a scalar metric
            self.log_scalar(f"{prefix}{k}", v, step)

        if lr is not None:
            self.log_scalar(f"{prefix}lr", lr, step)

        if model_out is not None and "gates" in model_out:
            gates = model_out["gates"].detach()
            # gate_std measures cross-sample variation in effective length —
            # this is the headline diagnostic for "self-adaptive" behaviour.
            self.log_scalar(f"{prefix}gate_std", gates.sum(dim=1).std(), step)
            self.log_scalar(f"{prefix}gate_mean", gates.mean(), step)
            self.log_histogram(f"{prefix}gate_distribution", gates.flatten(), step)
            # Per-position mean — pushed as a small grouped scalar so the user
            # can plot the "gate decay curve" alongside training progress.
            per_pos_mean = gates.mean(dim=0)  # (T,)
            for t in range(per_pos_mean.shape[0]):
                self.log_scalar(f"{prefix}gate_pos/g_{t:02d}", per_pos_mean[t], step)

    def close(self) -> None:
        self.writer.close()

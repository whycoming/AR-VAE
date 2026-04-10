"""Matplotlib visualization helpers for AR-VAE evaluation.

These implement the four visual artefacts described in CLAUDE.md §评估规范:

  1. quality-vs-length curves (L1 / PSNR / LPIPS vs prefix length)
  2. gate distribution per position (the "gate decay" bar chart)
  3. a reconstruction grid over multiple prefix lengths for representative
     images (simple + complex mix)
  4. per-image gate curves

All functions accept an optional ``save_path`` and return the Matplotlib
figure so callers can route them to TensorBoard (``add_figure``) or save to
disk.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib
import torch

matplotlib.use("Agg")  # headless backend — safe for Linux servers without X
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..losses.perceptual import imagenet_denormalize_to_unit  # noqa: E402


def _to_display(img: torch.Tensor) -> np.ndarray:
    """(3, H, W) ImageNet-normalised -> (H, W, 3) in [0, 1] for imshow."""
    if img.dim() != 3:
        raise ValueError(f"expected (3, H, W), got {tuple(img.shape)}")
    img_11 = imagenet_denormalize_to_unit(img.unsqueeze(0))[0]
    img_01 = ((img_11 + 1.0) / 2.0).clamp(0, 1)
    return img_01.detach().cpu().permute(1, 2, 0).numpy()


# ---------------------------------------------------------------------- curves
def plot_quality_vs_length(
    curve: Mapping[int, Mapping[str, float]],
    metrics: Sequence[str] = ("l1", "psnr", "lpips"),
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot one panel per metric, x = prefix length, y = metric value.

    ``curve`` is the dict returned by ``eval.reconstruction_curve``: mapping
    ``prefix_len -> {metric_name: value}``.
    """
    prefix_lens = sorted(curve.keys())
    available = [m for m in metrics if m in curve[prefix_lens[0]]]
    n = len(available)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.2), squeeze=False)
    axes_flat = axes[0]
    for ax, metric in zip(axes_flat, available):
        values = [curve[k][metric] for k in prefix_lens]
        ax.plot(prefix_lens, values, marker="o")
        ax.set_xlabel("prefix length")
        ax.set_ylabel(metric.upper())
        ax.set_title(f"{metric} vs length")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ----------------------------------------------------------------- gate curves
def plot_gate_distribution(
    gates: torch.Tensor,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Bar plot of mean g_t per position, with a 1-sigma band across samples.

    ``gates`` has shape (B, T).
    """
    g = gates.detach().float().cpu().numpy()  # (B, T)
    mean = g.mean(axis=0)
    std = g.std(axis=0)
    positions = np.arange(g.shape[1])

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(positions, mean, yerr=std, capsize=2, alpha=0.8)
    ax.set_xlabel("latent position t")
    ax.set_ylabel("mean g_t (± 1σ)")
    ax.set_title("gate distribution")
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_per_image_gate_curves(
    gates: torch.Tensor,
    save_path: str | Path | None = None,
    max_curves: int = 16,
) -> plt.Figure:
    """Overlay individual g_t curves — one line per sample.

    This makes the "self-adaptive" behaviour visible: different images should
    produce gate curves that drop at different rates.
    """
    g = gates.detach().float().cpu().numpy()
    n = min(max_curves, g.shape[0])
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for i in range(n):
        ax.plot(g[i], alpha=0.6, lw=1.2)
    ax.set_xlabel("latent position t")
    ax.set_ylabel("g_t")
    ax.set_title(f"per-image gate curves (n={n})")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# -------------------------------------------------------------- reconstruction
def plot_reconstruction_grid(
    originals: torch.Tensor,
    recons_by_length: Mapping[int, torch.Tensor],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Build a grid: rows = images, columns = (original, recon@k1, recon@k2, ...).

    ``originals``: (B, 3, H, W) in ImageNet-normalised space.
    ``recons_by_length``: ``{prefix_len: (B, 3, H, W)}`` in the same space.
    """
    prefix_lens = sorted(recons_by_length.keys())
    n_rows = originals.shape[0]
    n_cols = 1 + len(prefix_lens)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(1.6 * n_cols, 1.6 * n_rows), squeeze=False
    )
    for r in range(n_rows):
        axes[r, 0].imshow(_to_display(originals[r]))
        axes[r, 0].set_axis_off()
        if r == 0:
            axes[r, 0].set_title("original", fontsize=9)
        for c, k in enumerate(prefix_lens, start=1):
            axes[r, c].imshow(_to_display(recons_by_length[k][r]))
            axes[r, c].set_axis_off()
            if r == 0:
                axes[r, c].set_title(f"k={k}", fontsize=9)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig

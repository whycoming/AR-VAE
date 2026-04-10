"""Smoke tests for matplotlib visualisation helpers.

These do not assert anything about the plot contents — they just verify the
functions run without error on representative tensors and return a Figure.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from ar_vae.utils.visualize import (  # noqa: E402
    plot_gate_distribution,
    plot_per_image_gate_curves,
    plot_quality_vs_length,
    plot_reconstruction_grid,
)


def test_plot_quality_vs_length() -> None:
    curve = {
        1: {"l1": 0.5, "psnr": 10.0, "lpips": 0.4},
        4: {"l1": 0.3, "psnr": 15.0, "lpips": 0.25},
        16: {"l1": 0.1, "psnr": 22.0, "lpips": 0.1},
    }
    fig = plot_quality_vs_length(curve)
    assert fig is not None
    plt.close(fig)


def test_plot_gate_distribution_and_curves() -> None:
    torch.manual_seed(0)
    gates = torch.linspace(1, 0, 16).unsqueeze(0).expand(4, -1) * (
        1.0 - 0.1 * torch.rand(4, 16)
    )
    fig1 = plot_gate_distribution(gates)
    fig2 = plot_per_image_gate_curves(gates)
    plt.close(fig1)
    plt.close(fig2)


def test_plot_reconstruction_grid() -> None:
    torch.manual_seed(0)
    originals = torch.randn(4, 3, 32, 32)
    recons = {
        1: torch.randn(4, 3, 32, 32),
        4: torch.randn(4, 3, 32, 32),
        16: torch.randn(4, 3, 32, 32),
    }
    fig = plot_reconstruction_grid(originals, recons)
    plt.close(fig)

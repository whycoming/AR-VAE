"""Inference helpers: adaptive encode / decode with early stopping."""
from __future__ import annotations

from contextlib import contextmanager

import torch

from .models import ARVAE


@contextmanager
def _temporarily_eval(model: torch.nn.Module):
    """Flip a module to eval() and restore its prior training state on exit.

    Plain ``model.eval()`` inside a helper is a footgun — if you call the
    helper mid-training (e.g. for sanity logging), the model silently stays
    in eval mode afterwards and dropout / BN updates stop. This context
    manager makes the change scoped.
    """
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def encode_adaptive(
    model: ARVAE,
    x: torch.Tensor,
    gate_threshold: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Adaptive encoding.

    Returns:
        z_tilde: (B, Tmax, D) — fully gated latents
        gates:   (B, Tmax)
        t_star:  (B,) int64 — effective length (first index where g_t < threshold)
    """
    with _temporarily_eval(model):
        out = model(x)
    gates = out["gates"]
    z_tilde = out["z_tilde"]

    below = gates < gate_threshold
    # First True along dim 1. argmax on a bool tensor returns the first True
    # index; if a row has no True, argmax gives 0, so handle it explicitly.
    first_below = below.float().argmax(dim=1)
    all_above = (~below).all(dim=1)
    t_star = torch.where(all_above, torch.full_like(first_below, gates.size(1)), first_below)
    return z_tilde, gates, t_star


@torch.no_grad()
def decode_prefix(model: ARVAE, z_tilde: torch.Tensor, prefix_len: int) -> torch.Tensor:
    """Decode only the first ``prefix_len`` tokens of a pre-computed ``z_tilde``."""
    with _temporarily_eval(model):
        z_input = torch.zeros_like(z_tilde)
        z_input[:, :prefix_len] = z_tilde[:, :prefix_len]
        return model.decoder(z_input)

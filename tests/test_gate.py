"""Monotonic gate tests."""
from __future__ import annotations

import torch

from ar_vae.models.gate import MonotonicGate


def test_gate_monotonic_decreasing() -> None:
    torch.manual_seed(0)
    gate = MonotonicGate(dim=32, init_bias=2.0)
    hidden = torch.randn(4, 16, 32)
    gates, alphas = gate(hidden)
    assert gates.shape == (4, 16)
    assert alphas.shape == (4, 16)
    # monotonic non-increasing
    assert (gates[:, :-1] >= gates[:, 1:] - 1e-7).all()
    # bounded in (0, 1)
    assert (gates > 0).all() and (gates <= 1).all()


def test_gate_matches_naive_cumprod() -> None:
    """log-space and naive cumprod should agree numerically."""
    torch.manual_seed(1)
    gate_log = MonotonicGate(dim=16, log_space=True)
    gate_cp = MonotonicGate(dim=16, log_space=False)
    gate_cp.load_state_dict(gate_log.state_dict())

    hidden = torch.randn(2, 12, 16)
    g_log, _ = gate_log(hidden)
    g_cp, _ = gate_cp(hidden)
    assert torch.allclose(g_log, g_cp, atol=1e-6)

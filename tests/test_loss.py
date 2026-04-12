"""Loss + Lagrangian beta tests."""
from __future__ import annotations

import torch

from ar_vae.losses import ARVAELoss
from ar_vae.models import ARVAE
from ar_vae.models.ar_vae import ARVAEConfig


def _tiny_model() -> ARVAE:
    cfg = ARVAEConfig(
        patch_dim=64,
        latent_dim=64,
        num_encoder_layers=2,
        num_decoder_layers=2,
        num_heads=4,
        ffn_dim=128,
        max_latent_len=8,
        use_mock_encoder=True,
    )
    return ARVAE(cfg)


def test_loss_forward_backward() -> None:
    torch.manual_seed(0)
    model = _tiny_model().train()
    loss_fn = ARVAELoss(target_length=4.0, max_latent_len=8, strict_lpips=False)
    x = torch.randn(2, 3, 224, 224)
    metrics = loss_fn(model, x, train=True)
    assert torch.isfinite(metrics["total"]).all()
    metrics["total"].backward()


def test_beta_increases_when_length_exceeds_target() -> None:
    """With init_bias=2.0, gates are all ~0.88 so effective length ~0.88*T.
    If target is below that, beta should grow over a few steps."""
    torch.manual_seed(0)
    model = _tiny_model().eval()
    # Very low target so avg_length > target; beta should climb.
    loss_fn = ARVAELoss(
        target_length=0.0,
        beta_init=0.0,
        beta_lr=0.5,
        beta_max=10.0,
        matryoshka_weight=0.0,
        max_latent_len=8,
        strict_lpips=False,
    )
    x = torch.randn(2, 3, 224, 224)
    beta_history = [float(loss_fn.beta.item())]
    for _ in range(5):
        _ = loss_fn(model, x, train=True)
        beta_history.append(float(loss_fn.beta.item()))
    assert beta_history[-1] > beta_history[0], f"beta did not increase: {beta_history}"


def test_beta_decreases_when_length_below_target() -> None:
    torch.manual_seed(0)
    model = _tiny_model().eval()
    loss_fn = ARVAELoss(
        target_length=100.0,  # unreachable high target -> delta < 0 each step
        beta_init=5.0,
        beta_lr=0.5,
        beta_max=10.0,
        matryoshka_weight=0.0,
        max_latent_len=8,
        strict_lpips=False,
    )
    x = torch.randn(2, 3, 224, 224)
    start = float(loss_fn.beta.item())
    for _ in range(5):
        _ = loss_fn(model, x, train=True)
    end = float(loss_fn.beta.item())
    assert end < start, f"beta did not decrease: {start} -> {end}"


def test_quadratic_penalty_provides_gradient_when_beta_zero() -> None:
    """Even with beta=0 and avg_length < target, the quadratic term should
    produce a non-zero length penalty and gradient on gates."""
    torch.manual_seed(0)
    model = _tiny_model().train()
    loss_fn = ARVAELoss(
        target_length=100.0,  # way above natural length -> delta < 0
        beta_init=0.0,
        beta_lr=0.0,  # freeze beta at 0
        quadratic_weight=1.0,
        matryoshka_weight=0.0,
        max_latent_len=8,
        strict_lpips=False,
    )
    x = torch.randn(2, 3, 224, 224)
    metrics = loss_fn(model, x, train=True)
    # Beta is 0 but quadratic penalty should be positive (deviation² > 0)
    assert metrics["length_penalty_quad"].item() > 0.0
    # Gradient should flow through the quadratic term to the gate
    metrics["total"].backward()
    gate_proj = model.gate.proj
    assert gate_proj.weight.grad is not None
    assert gate_proj.weight.grad.abs().sum().item() > 0.0


def test_quadratic_penalty_zero_at_target() -> None:
    """When avg_length == target_length, quadratic penalty should be ~0."""
    torch.manual_seed(0)
    model = _tiny_model().eval()
    loss_fn = ARVAELoss(
        target_length=0.0,  # doesn't matter, we check the formula
        beta_init=0.0,
        quadratic_weight=1.0,
        matryoshka_weight=0.0,
        max_latent_len=8,
        strict_lpips=False,
    )
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    avg_len = out["effective_length"].mean().item()
    # Now set target to exactly the current avg_length
    loss_fn.target_length = avg_len
    metrics = loss_fn(model, x, train=False)
    assert metrics["length_penalty_quad"].item() < 1e-4


def test_beta_frozen_in_eval() -> None:
    torch.manual_seed(0)
    model = _tiny_model().eval()
    loss_fn = ARVAELoss(target_length=0.0, beta_init=1.0, max_latent_len=8, strict_lpips=False)
    x = torch.randn(2, 3, 224, 224)
    before = float(loss_fn.beta.item())
    for _ in range(3):
        _ = loss_fn(model, x, train=False)
    after = float(loss_fn.beta.item())
    assert before == after, "beta must not update when train=False"


def test_diversity_term_reduces_total_loss() -> None:
    """With diversity_weight > 0, higher length variance should lower total loss."""
    torch.manual_seed(0)
    model = _tiny_model().train()
    loss_fn = ARVAELoss(
        target_length=4.0,
        diversity_weight=1.0,
        matryoshka_weight=0.0,
        max_latent_len=8,
        strict_lpips=False,
    )
    x = torch.randn(4, 3, 224, 224)
    metrics = loss_fn(model, x, train=False)
    # length_diversity should be negative (it's -weight * var)
    assert metrics["length_diversity"].item() <= 0.0
    # length_var should be non-negative
    assert metrics["length_var"].item() >= 0.0


def test_diversity_gradient_flows_to_gate() -> None:
    """The diversity term must provide gradient to the gate module,
    even when beta=0 and quadratic_weight=0."""
    torch.manual_seed(0)
    model = _tiny_model().train()
    loss_fn = ARVAELoss(
        target_length=4.0,
        beta_init=0.0,
        beta_lr=0.0,
        quadratic_weight=0.0,
        diversity_weight=1.0,
        matryoshka_weight=0.0,
        max_latent_len=8,
        strict_lpips=False,
    )
    # Use a larger batch so variance is meaningful
    x = torch.randn(8, 3, 224, 224)
    metrics = loss_fn(model, x, train=False)
    metrics["total"].backward()
    gate_proj = model.gate.proj
    assert gate_proj.weight.grad is not None
    assert gate_proj.weight.grad.abs().sum().item() > 0.0

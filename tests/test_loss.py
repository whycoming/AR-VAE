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

"""ARVAELoss tests: Matryoshka prefix reconstruction + Lagrangian dual-ascent beta.

The loss is

    L = D(x, x_hat)
      + matryoshka_weight * D(x, Decode(z_tilde[:k]))      k ~ Uniform[1, k_max)
      + beta * (avg_length - target_length)                beta dual-ascended

with a gate warm-up phase (controlled by ``gate_warmup_steps``) that bypasses
the gate, freezes beta and zeros the length penalty so the decoder learns to
depend on z before length pressure kicks in.

These tests run with lpips_weight=0 so the perceptual model isn't required.
"""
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


def _tiny_loss(**overrides) -> ARVAELoss:
    """ARVAELoss with sane test defaults: warm-up off, LPIPS off."""
    defaults: dict = dict(
        target_length=4.0,
        lpips_weight=0.0,
        beta_init=0.0,
        beta_lr=0.01,
        beta_max=10.0,
        matryoshka_weight=0.5,
        max_latent_len=8,
        gate_warmup_steps=0,
        strict_lpips=False,
    )
    defaults.update(overrides)
    return ARVAELoss(**defaults)


def test_loss_forward_backward() -> None:
    torch.manual_seed(0)
    model = _tiny_model().train()
    loss_fn = _tiny_loss()
    x = torch.randn(2, 3, 224, 224)
    metrics = loss_fn(model, x, train=True, step=10)
    assert torch.isfinite(metrics["total"]).all()
    metrics["total"].backward()


def test_distortion_terms_non_negative() -> None:
    """L1 + lambda*LPIPS is by construction >= 0 — both main and matryoshka."""
    torch.manual_seed(0)
    model = _tiny_model().eval()
    loss_fn = _tiny_loss()
    for seed in range(5):
        torch.manual_seed(seed)
        x = torch.randn(4, 3, 224, 224)
        metrics = loss_fn(model, x, train=False, step=10)
        assert metrics["distortion"].item() >= 0.0
        assert metrics["distortion_matryoshka"].item() >= 0.0


def test_matryoshka_zero_and_beta_zero_recovers_distortion() -> None:
    """matryoshka_weight=0 + beta=0 + warm-up off => total == distortion."""
    torch.manual_seed(0)
    model = _tiny_model().eval()
    loss_fn = _tiny_loss(matryoshka_weight=0.0, beta_init=0.0)
    x = torch.randn(2, 3, 224, 224)
    metrics = loss_fn(model, x, train=False, step=10)
    assert torch.allclose(metrics["total"], metrics["distortion"])
    assert metrics["length_penalty"].item() == 0.0


def test_beta_grows_when_avg_length_exceeds_target() -> None:
    """Dual ascent: avg_length > target => beta increases."""
    torch.manual_seed(0)
    model = _tiny_model().train()
    # Tiny target_length: untrained gates start near 0.88 each (init_bias=2.0)
    # so avg_length on 8 latents is well above 0.5.
    loss_fn = _tiny_loss(target_length=0.5, beta_init=0.0, beta_lr=0.5)
    x = torch.randn(2, 3, 224, 224)
    initial_beta = loss_fn.beta.item()
    for step in range(5):
        loss_fn(model, x, train=True, step=step)
    assert loss_fn.beta.item() > initial_beta, (
        f"beta did not grow under positive length_dev: "
        f"{initial_beta} -> {loss_fn.beta.item()}"
    )


def test_beta_clamped_to_non_negative() -> None:
    """Dual variable for an inequality constraint must stay >= 0.

    Set target_length far above any achievable avg_length so length_dev is
    always negative and the unclipped update would push beta below zero.
    """
    torch.manual_seed(0)
    model = _tiny_model().eval()
    loss_fn = _tiny_loss(target_length=100.0, beta_init=0.0, beta_lr=1.0)
    x = torch.randn(2, 3, 224, 224)
    for step in range(5):
        loss_fn(model, x, train=True, step=step)
    assert loss_fn.beta.item() >= 0.0


def test_beta_clamped_to_max() -> None:
    """Dual variable is capped at beta_max."""
    torch.manual_seed(0)
    model = _tiny_model().eval()
    loss_fn = _tiny_loss(
        target_length=0.0, beta_init=0.0, beta_lr=10.0, beta_max=2.0
    )
    x = torch.randn(2, 3, 224, 224)
    for step in range(20):
        loss_fn(model, x, train=True, step=step)
    assert loss_fn.beta.item() <= 2.0 + 1e-6


def test_beta_does_not_update_in_eval() -> None:
    """train=False must not mutate the dual variable buffer."""
    torch.manual_seed(0)
    model = _tiny_model().eval()
    loss_fn = _tiny_loss(target_length=0.0, beta_init=0.0, beta_lr=1.0)
    x = torch.randn(2, 3, 224, 224)
    initial_beta = loss_fn.beta.item()
    for step in range(5):
        loss_fn(model, x, train=False, step=step)
    assert loss_fn.beta.item() == initial_beta


def test_warmup_freezes_beta_and_zeros_penalty() -> None:
    """During warm-up, length_penalty == 0 and beta is frozen — even with train=True."""
    torch.manual_seed(0)
    model = _tiny_model().train()
    loss_fn = _tiny_loss(
        target_length=0.0, beta_init=0.5, beta_lr=1.0, gate_warmup_steps=5
    )
    x = torch.randn(2, 3, 224, 224)
    initial_beta = loss_fn.beta.item()

    for step in range(5):  # all in warm-up
        metrics = loss_fn(model, x, train=True, step=step)
        assert metrics["length_penalty"].item() == 0.0, (
            f"length_penalty must be zero during warm-up, got "
            f"{metrics['length_penalty'].item()} at step {step}"
        )
        assert metrics["in_warmup"].item() == 1.0
    assert loss_fn.beta.item() == initial_beta, "beta must be frozen during warm-up"

    # Step out of warm-up — penalty engages and beta becomes mutable.
    metrics = loss_fn(model, x, train=True, step=10)
    assert metrics["in_warmup"].item() == 0.0
    assert metrics["length_penalty"].item() != 0.0


def test_warmup_uses_raw_z_main_path() -> None:
    """During warm-up the decoder receives raw z (gate is bypassed)."""
    torch.manual_seed(0)
    model = _tiny_model().eval()
    loss_fn = _tiny_loss(gate_warmup_steps=10)
    x = torch.randn(2, 3, 224, 224)
    metrics = loss_fn(model, x, train=False, step=0)  # in warm-up
    out = metrics["model_out"]
    expected = model.decoder(out["z"])
    assert torch.allclose(out["x_hat"], expected, atol=1e-6), (
        "during warm-up, x_hat must equal decoder(raw z), but it differs"
    )


def test_post_warmup_uses_gated_z() -> None:
    """After warm-up the decoder uses z * gates."""
    torch.manual_seed(0)
    model = _tiny_model().eval()
    loss_fn = _tiny_loss(gate_warmup_steps=0)
    x = torch.randn(2, 3, 224, 224)
    metrics = loss_fn(model, x, train=False, step=10)
    out = metrics["model_out"]
    expected = model.decoder(out["z_tilde"])
    assert torch.allclose(out["x_hat"], expected, atol=1e-6)


def test_per_sample_effective_length() -> None:
    """Different inputs produce different per-sample effective_length.

    Without input-dependent gate values the auto-adaptive length premise of the
    architecture is dead. We assert a weak property: two clearly different
    images yield distinguishable batch-mean lengths.
    """
    torch.manual_seed(0)
    model = _tiny_model().train()
    x_easy = torch.zeros(2, 3, 224, 224)
    x_hard = torch.randn(2, 3, 224, 224) * 3.0

    out_easy = model(x_easy)
    out_hard = model(x_hard)

    len_easy = out_easy["effective_length"].mean().item()
    len_hard = out_hard["effective_length"].mean().item()

    assert abs(len_easy - len_hard) > 1e-4, (
        f"effective_length is input-independent (easy={len_easy}, hard={len_hard}); "
        "the model is not responding to the input at all"
    )


def test_metrics_dict_keys() -> None:
    """The metrics contract: every key the trainer/logger relies on is present."""
    torch.manual_seed(0)
    model = _tiny_model().eval()
    loss_fn = _tiny_loss()
    x = torch.randn(2, 3, 224, 224)
    m = loss_fn(model, x, train=False, step=10)
    expected_keys = {
        "total",
        "distortion",
        "distortion_matryoshka",
        "l1",
        "lpips",
        "l1_matryoshka",
        "lpips_matryoshka",
        "avg_length",
        "length_dev",
        "length_penalty",
        "beta",
        "matryoshka_k",
        "target_length",
        "in_warmup",
        "model_out",
    }
    missing = expected_keys - set(m.keys())
    assert not missing, f"metrics dict missing keys: {missing}"

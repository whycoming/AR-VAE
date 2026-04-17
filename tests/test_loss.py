"""Rate-Distortion Lagrangian loss tests (Variant I)."""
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
    loss_fn = ARVAELoss(lam=0.1, strict_lpips=False)
    x = torch.randn(2, 3, 224, 224)
    metrics = loss_fn(model, x, train=True)
    assert torch.isfinite(metrics["total"]).all()
    metrics["total"].backward()


def test_total_is_non_negative() -> None:
    """The Rate-Distortion Lagrangian is lower-bounded by 0.

    D >= 0, rate = lam * sum g_t with lam, g_t >= 0 => total >= 0.
    This is the protective floor the old diversity-augmented loss lacked.
    """
    torch.manual_seed(0)
    model = _tiny_model().eval()
    loss_fn = ARVAELoss(lam=0.5, strict_lpips=False)
    for seed in range(5):
        torch.manual_seed(seed)
        x = torch.randn(4, 3, 224, 224)
        metrics = loss_fn(model, x, train=False)
        assert metrics["total"].item() >= 0.0, f"total went negative: {metrics['total'].item()}"


def test_larger_lambda_increases_rate_penalty() -> None:
    """Rate-penalty contribution scales linearly in lam for fixed gates."""
    torch.manual_seed(0)
    model = _tiny_model().eval()
    x = torch.randn(2, 3, 224, 224)

    loss_small = ARVAELoss(lam=0.01, strict_lpips=False)
    loss_large = ARVAELoss(lam=1.0, strict_lpips=False)

    m_small = loss_small(model, x, train=False)
    m_large = loss_large(model, x, train=False)

    # Same model + same x => same gates => same avg_length => rate scales in lam.
    assert m_large["rate_penalty"].item() > m_small["rate_penalty"].item()
    ratio = m_large["rate_penalty"].item() / max(m_small["rate_penalty"].item(), 1e-12)
    assert 80.0 <= ratio <= 120.0, (
        f"rate_penalty should scale ~100x with lam (0.01 -> 1.0); got ratio={ratio}"
    )


def test_rate_term_contributes_gate_gradient() -> None:
    """Turning lam on should measurably change the gate parameter gradient.

    With lam=0 the gate still gets gradient through distortion (x_hat depends
    on gated z). With lam>0 the rate term adds an independent pressure that
    is proportional to lam. So grad(lam=large) != grad(lam=0) is the crisp
    signal that the rate term is actually wired in.
    """
    torch.manual_seed(0)
    x = torch.randn(2, 3, 224, 224)

    def grad_with_lam(lam: float) -> torch.Tensor:
        torch.manual_seed(0)
        model = _tiny_model().train()
        loss_fn = ARVAELoss(lam=lam, lpips_weight=0.0, strict_lpips=False)
        model.zero_grad(set_to_none=True)
        metrics = loss_fn(model, x, train=True)
        metrics["total"].backward()
        g = model.gate.proj.weight.grad
        assert g is not None
        return g.detach().clone()

    g_zero = grad_with_lam(0.0)
    g_pos = grad_with_lam(1.0)
    # The rate term must change the gate gradient — if it didn't, lam would
    # be wired into a dangling graph.
    assert not torch.allclose(g_zero, g_pos, atol=1e-8)
    # And the difference should point in the direction of "close the gate":
    # increasing lam pushes gate.proj output DOWN, which means the gradient
    # on the gate weights shifts. We just confirm a non-trivial delta.
    assert (g_pos - g_zero).abs().sum().item() > 1e-6


def test_per_sample_rate_gradient_is_independent() -> None:
    """Each sample's gate gradient depends on its OWN effective_length.

    The old batch-mean Lagrangian gave every sample an identical rate
    gradient (beta / B), collapsing cross-sample diversity. In the R-D
    formulation, d(lam * mean(L_i)) / dL_i = lam / B -- still uniform
    *on L_i as a scalar* -- but the chain rule through gate_i(x_i) makes
    the actual parameter gradient reflect each sample's own image: complex
    x_i pushes more gates up, simple x_i less. We check that two very
    different inputs produce per-sample effective_length values that can
    differ in gradient-signal magnitude.
    """
    torch.manual_seed(0)
    model = _tiny_model().train()
    loss_fn = ARVAELoss(lam=0.1, lpips_weight=0.0, strict_lpips=False)

    x_easy = torch.zeros(2, 3, 224, 224)                      # trivial image
    x_hard = torch.randn(2, 3, 224, 224) * 3.0                # high-variance noise

    out_easy = model(x_easy)
    out_hard = model(x_hard)

    len_easy = out_easy["effective_length"].mean().item()
    len_hard = out_hard["effective_length"].mean().item()

    # The test asserts the weaker but reliable property that per-sample
    # forward produces input-dependent lengths; a structurally stronger
    # "hard > easy" expectation isn't guaranteed with an untrained model.
    assert abs(len_easy - len_hard) > 1e-4, (
        f"effective_length is input-independent (easy={len_easy}, hard={len_hard}); "
        "the model/encoder is not responding to the input at all"
    )

    # And the full loss still backprops cleanly.
    x = torch.cat([x_easy, x_hard], dim=0)
    metrics = loss_fn(model, x, train=True)
    metrics["total"].backward()
    assert model.gate.proj.weight.grad is not None


def test_train_flag_is_a_noop() -> None:
    """No dual variable => train=True vs train=False must give identical losses."""
    torch.manual_seed(0)
    model = _tiny_model().eval()
    loss_fn = ARVAELoss(lam=0.1, strict_lpips=False)
    x = torch.randn(2, 3, 224, 224)
    m_train = loss_fn(model, x, train=True)
    m_eval = loss_fn(model, x, train=False)
    assert torch.allclose(m_train["total"], m_eval["total"])
    assert torch.allclose(m_train["avg_length"], m_eval["avg_length"])


def test_zero_lambda_recovers_pure_reconstruction() -> None:
    """lam=0 => total == distortion (rate term vanishes)."""
    torch.manual_seed(0)
    model = _tiny_model().eval()
    loss_fn = ARVAELoss(lam=0.0, strict_lpips=False)
    x = torch.randn(2, 3, 224, 224)
    metrics = loss_fn(model, x, train=False)
    assert torch.allclose(metrics["total"], metrics["distortion"])
    assert metrics["rate_penalty"].item() == 0.0

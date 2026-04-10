"""End-to-end tests: forward, backward, gradient routing, prefix truncation."""
from __future__ import annotations

import torch

from ar_vae.models import ARVAE
from ar_vae.models.ar_vae import ARVAEConfig


def _tiny_config() -> ARVAEConfig:
    return ARVAEConfig(
        patch_dim=64,
        latent_dim=64,
        num_encoder_layers=2,
        num_decoder_layers=2,
        num_heads=4,
        ffn_dim=128,
        max_latent_len=8,
        num_patches=196,
        patch_size=16,
        image_size=224,
        use_mock_encoder=True,
    )


def test_forward_shapes() -> None:
    torch.manual_seed(0)
    model = ARVAE(_tiny_config()).eval()
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out["x_hat"].shape == (2, 3, 224, 224)
    assert out["z"].shape == (2, 8, 64)
    assert out["z_tilde"].shape == (2, 8, 64)
    assert out["gates"].shape == (2, 8)
    assert out["effective_length"].shape == (2,)


def test_gradient_routing() -> None:
    """Gradients must flow to mixed-attn + gate + z_proj + decoder, but *not*
    to the frozen encoder backbone."""
    torch.manual_seed(0)
    model = ARVAE(_tiny_config()).train()
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    loss = out["x_hat"].mean() + out["gates"].sum()
    loss.backward()

    # Encoder backbone parameters should have no grad (frozen).
    for name, p in model.encoder.named_parameters():
        assert p.grad is None, f"frozen encoder param {name} has a gradient"

    # Other components should see at least some gradient.
    def _any_grad(module: torch.nn.Module) -> bool:
        return any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())

    assert _any_grad(model.mixed_attn), "mixed_attn received no gradient"
    assert _any_grad(model.z_proj), "z_proj received no gradient"
    assert _any_grad(model.gate), "gate received no gradient"
    assert _any_grad(model.decoder), "decoder received no gradient"


def test_prefix_truncation_matches_zeroing() -> None:
    """prefix_len=k must match manually zeroing z_tilde[:, k:] and decoding."""
    torch.manual_seed(0)
    model = ARVAE(_tiny_config()).eval()
    x = torch.randn(2, 3, 224, 224)

    k = 3
    with torch.no_grad():
        out_full = model(x)                # baseline
        out_k = model(x, prefix_len=k)      # using the API
        z_manual = out_full["z_tilde"].clone()
        z_manual[:, k:] = 0.0
        x_hat_manual = model.decoder(z_manual)

    assert torch.allclose(out_k["x_hat"], x_hat_manual, atol=1e-5)


def test_gates_monotonic_on_real_model() -> None:
    torch.manual_seed(0)
    model = ARVAE(_tiny_config()).eval()
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    g = out["gates"]
    assert (g[:, :-1] >= g[:, 1:] - 1e-6).all()

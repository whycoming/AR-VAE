"""Inference / adaptive encode tests."""
from __future__ import annotations

import torch

from ar_vae.inference import decode_prefix, encode_adaptive
from ar_vae.models import ARVAE
from ar_vae.models.ar_vae import ARVAEConfig


def _tiny_model(init_bias: float = 2.0) -> ARVAE:
    cfg = ARVAEConfig(
        patch_dim=64,
        latent_dim=64,
        num_encoder_layers=2,
        num_decoder_layers=2,
        num_heads=4,
        ffn_dim=128,
        max_latent_len=8,
        gate_init_bias=init_bias,
        use_mock_encoder=True,
    )
    return ARVAE(cfg)


def test_encode_adaptive_all_above_threshold() -> None:
    """With a very low threshold, the adaptive length should saturate at Tmax."""
    torch.manual_seed(0)
    model = _tiny_model(init_bias=4.0)  # sigmoids ~0.98 -> all g_t stay high
    x = torch.randn(2, 3, 224, 224)
    z_tilde, gates, t_star = encode_adaptive(model, x, gate_threshold=0.001)
    assert (t_star == gates.shape[1]).all(), f"expected Tmax, got {t_star.tolist()}"


def test_encode_adaptive_early_stop() -> None:
    """With a bias so low that gates decay fast, t_star should be < Tmax."""
    torch.manual_seed(0)
    model = _tiny_model(init_bias=-2.0)  # sigmoids ~0.12 -> very fast decay
    x = torch.randn(2, 3, 224, 224)
    _, gates, t_star = encode_adaptive(model, x, gate_threshold=0.05)
    assert (t_star < gates.shape[1]).all(), f"expected early stop, got {t_star.tolist()}"


def test_decode_prefix_matches_model_prefix() -> None:
    torch.manual_seed(0)
    model = _tiny_model().eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out_full = model(x)
        x_hat_api = model(x, prefix_len=4)["x_hat"]
        x_hat_util = decode_prefix(model, out_full["z_tilde"], prefix_len=4)
    assert torch.allclose(x_hat_api, x_hat_util, atol=1e-5)


def test_encode_adaptive_first_position_below_threshold() -> None:
    """Edge case: if even g_1 is below the threshold, t_star should be 0."""
    torch.manual_seed(0)
    model = _tiny_model(init_bias=-10.0)  # sigmoids ~5e-5, g_1 tiny too
    x = torch.randn(2, 3, 224, 224)
    _, gates, t_star = encode_adaptive(model, x, gate_threshold=0.5)
    # With such a low init_bias, g_1 is well below 0.5, so the first below
    # index is 0.
    assert (t_star == 0).all(), f"expected t_star=0, got {t_star.tolist()}"
    assert (gates[:, 0] < 0.5).all()


def test_encode_adaptive_preserves_training_mode() -> None:
    """The helper must not leave the model in eval mode after returning."""
    model = _tiny_model()
    model.train()  # put it in train mode
    x = torch.randn(2, 3, 224, 224)
    encode_adaptive(model, x)
    assert model.training is True, "encode_adaptive leaked eval() to the caller"

"""Mask-correctness tests for the mixed-attention transformer.

The critical property: latent_t's output should depend only on z_1..z_t (and
all patch tokens), not on z_{t+1..T}. We verify this by perturbing the
*input-side* latent queries at positions > t and confirming the output at
position t is unchanged.

Because the learnable latent queries live in ``nn.Parameter``, we cannot
perturb them via autograd. Instead we monkey-patch the module so we can
inject two different latent-query tensors and compare the resulting hidden
states at the latent positions.
"""
from __future__ import annotations

import torch

from ar_vae.models.mixed_attention import (
    MixedAttentionTransformer,
    build_attention_mask,
)


def _run_with_custom_latents(
    model: MixedAttentionTransformer,
    patches: torch.Tensor,
    latents: torch.Tensor,
) -> torch.Tensor:
    """Mirror ``MixedAttentionTransformer.forward`` but inject ``latents``.

    This isolates the mask behavior: patches are the same, only the latent
    side changes. The function returns the hidden states at latent positions.
    """
    B, N, _ = patches.shape
    v = model.patch_proj(patches) + model.patch_pos
    z = latents + model.latent_pos  # use the caller-supplied latent values
    x = torch.cat([v, z], dim=1)
    mask = build_attention_mask(N, latents.shape[1], patches.device)
    for block in model.blocks:
        x = block(x, attn_mask=mask)
    x = model.norm(x)
    return x[:, N:, :]


def test_latent_causality_via_perturbation() -> None:
    torch.manual_seed(0)
    N, T, D = 16, 8, 64
    model = MixedAttentionTransformer(
        patch_dim=D,
        latent_dim=D,
        num_layers=2,
        num_heads=4,
        ffn_dim=4 * D,
        max_latent_len=T,
        num_patches=N,
    ).eval()

    patches = torch.randn(2, N, D)
    latents_a = torch.randn(2, T, D) * 0.1
    latents_b = latents_a.clone()

    t = 3  # perturb positions > t
    latents_b[:, t + 1 :] = latents_b[:, t + 1 :] + torch.randn_like(latents_b[:, t + 1 :])

    with torch.no_grad():
        out_a = _run_with_custom_latents(model, patches, latents_a)
        out_b = _run_with_custom_latents(model, patches, latents_b)

    # Positions 0..t should be identical (causal mask prevents leakage).
    assert torch.allclose(out_a[:, : t + 1], out_b[:, : t + 1], atol=1e-5), (
        "latent_t outputs leaked information from z_{>t}; causal mask is broken"
    )
    # Positions >t should change (sanity: the perturbation actually did something).
    assert not torch.allclose(out_a[:, t + 1 :], out_b[:, t + 1 :], atol=1e-5)


def test_mask_shape_and_values() -> None:
    N, T = 4, 3
    mask = build_attention_mask(N, T, torch.device("cpu"))
    assert mask.shape == (N + T, N + T)
    # patch -> patch all True
    assert mask[:N, :N].all()
    # patch -> latent all False
    assert not mask[:N, N:].any()
    # latent -> patch all True
    assert mask[N:, :N].all()
    # latent -> latent lower triangular
    expected_causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
    assert torch.equal(mask[N:, N:], expected_causal)

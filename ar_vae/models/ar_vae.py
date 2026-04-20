"""End-to-end AR-VAE model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn

from .decoder import PixelDecoder
from .encoder import DINOv3Encoder
from .gate import MonotonicGate
from .mixed_attention import MixedAttentionTransformer


@dataclass
class ARVAEConfig:
    patch_dim: int = 768
    latent_dim: int = 768
    decoder_dim: int | None = None  # defaults to latent_dim if None
    num_encoder_layers: int = 8
    num_decoder_layers: int = 8
    num_heads: int = 12
    ffn_dim: int = 3072
    max_latent_len: int = 32
    num_patches: int = 196
    patch_size: int = 16
    image_size: int = 224
    dropout: float = 0.0
    gate_init_bias: float = 2.0
    dinov3_model_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    dinov3_num_prefix_tokens: int = 5
    use_mock_encoder: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ARVAEConfig":
        fields = {k: v for k, v in data.items() if k in cls.__annotations__}
        return cls(**fields)


class ARVAE(nn.Module):
    """AR-VAE: DINOv3 patches -> mixed attention -> gated latents -> decoder."""

    def __init__(self, config: ARVAEConfig) -> None:
        super().__init__()
        self.config = config

        self.encoder = DINOv3Encoder(
            model_name=config.dinov3_model_name,
            num_prefix_tokens=config.dinov3_num_prefix_tokens,
            patch_dim=config.patch_dim,
            num_patches=config.num_patches,
            use_mock=config.use_mock_encoder,
        )

        self.mixed_attn = MixedAttentionTransformer(
            patch_dim=config.patch_dim,
            latent_dim=config.latent_dim,
            num_layers=config.num_encoder_layers,
            num_heads=config.num_heads,
            ffn_dim=config.ffn_dim,
            max_latent_len=config.max_latent_len,
            num_patches=config.num_patches,
            dropout=config.dropout,
        )

        self.z_proj = nn.Linear(config.latent_dim, config.latent_dim)
        self.gate = MonotonicGate(config.latent_dim, init_bias=config.gate_init_bias)

        decoder_dim = config.decoder_dim if config.decoder_dim is not None else config.latent_dim
        self.decoder = PixelDecoder(
            latent_dim=config.latent_dim,
            decoder_dim=decoder_dim,
            num_layers=config.num_decoder_layers,
            num_heads=config.num_heads,
            num_patches=config.num_patches,
            patch_size=config.patch_size,
            ffn_dim=config.ffn_dim,
            dropout=config.dropout,
        )

    # ---------------------------------------------------------------- helpers
    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        x: torch.Tensor,
        prefix_len: Optional[int] = None,
        use_gate: bool = True,
    ) -> dict[str, torch.Tensor]:
        """
        x: (B, 3, H, W) — ImageNet-normalised images.
        prefix_len: if given, zero out latents beyond this index before decoding.
        use_gate: when False, decoder sees raw z (gate still computed for logging).
                  Used during the gate warm-up phase so the decoder learns to
                  depend on z before the gate is allowed to close — without this,
                  the decoder converges on a "mean image" reconstruction that
                  ignores z entirely, and gates collapse to zero.

        Returns a dict with keys:
            x_hat, z, z_tilde, gates, alphas, effective_length, latent_hidden
        """
        # Encoder is frozen; forward runs under no_grad inside.
        patches = self.encoder(x)                            # (B, N, patch_dim)

        latent_hidden = self.mixed_attn(patches)             # (B, T, D)
        z = self.z_proj(latent_hidden)                       # (B, T, D)
        gates, alphas = self.gate(latent_hidden)             # (B, T), (B, T)

        z_tilde = z * gates.unsqueeze(-1)                    # (B, T, D)
        z_recon = z if not use_gate else z_tilde             # decoder input before prefix mask

        if prefix_len is not None:
            if prefix_len < 0 or prefix_len > z_tilde.shape[1]:
                raise ValueError(
                    f"prefix_len must be in [0, {z_tilde.shape[1]}], got {prefix_len}"
                )
            mask = torch.zeros_like(z_recon)
            mask[:, :prefix_len] = 1.0
            z_input = z_recon * mask
        else:
            z_input = z_recon

        x_hat = self.decoder(z_input)

        return {
            "x_hat": x_hat,
            "z": z,
            "z_tilde": z_tilde,
            "gates": gates,
            "alphas": alphas,
            "effective_length": gates.sum(dim=1),
            "latent_hidden": latent_hidden,
        }

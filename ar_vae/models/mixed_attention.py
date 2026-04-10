"""Mixed-attention transformer: patches + learnable latent queries.

Attention rules:
    patch -> patch  : bidirectional
    patch -> latent : NOT visible
    latent -> patch : fully visible
    latent -> latent: causal (lower triangular)

Single joint sequence [v_1..v_N, z_1..z_T] with a boolean mask passed to
``F.scaled_dot_product_attention``. In PyTorch's SDPA, a boolean ``attn_mask``
uses ``True`` for *allowed* positions.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_attention_mask(N: int, T: int, device: torch.device) -> torch.Tensor:
    """Boolean (L, L) attention mask with L = N + T.

    ``mask[i, j] = True`` means query i can attend to key j.
    """
    L = N + T
    mask = torch.zeros(L, L, dtype=torch.bool, device=device)
    # patch <-> patch: bidirectional
    mask[:N, :N] = True
    # latent -> patch: all visible
    mask[N:, :N] = True
    # latent -> latent: causal (includes self)
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))
    mask[N:, N:] = causal
    # patch -> latent stays False (default) — patches never see latents
    return mask


class MultiHeadSelfAttention(nn.Module):
    """A thin wrapper around ``F.scaled_dot_product_attention``.

    Accepts a boolean ``attn_mask`` of shape (L, L) or (B, L, L).
    """

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.dropout_p = dropout

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, L, Dh)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # SDPA expects attn_mask broadcastable to (B, H, L, L).
        if attn_mask.dim() == 2:
            mask = attn_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, L, L)
        elif attn_mask.dim() == 3:
            mask = attn_mask.unsqueeze(1)  # (B, 1, L, L)
        else:
            mask = attn_mask

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout_p if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(B, L, D)
        return self.proj(out)


class MixedAttentionBlock(nn.Module):
    """Pre-LayerNorm transformer block with a custom attention mask."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class MixedAttentionTransformer(nn.Module):
    """Turns (B, N, patch_dim) patches into (B, T, latent_dim) latent features.

    Patch features are first projected to ``latent_dim``. Learnable latent query
    tokens (initialised small) are concatenated along the sequence dimension.
    A single joint-sequence attention with the custom mask routes information
    from patches into latents causally.
    """

    def __init__(
        self,
        patch_dim: int = 768,
        latent_dim: int = 768,
        num_layers: int = 8,
        num_heads: int = 12,
        ffn_dim: int = 3072,
        max_latent_len: int = 32,
        num_patches: int = 196,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.patch_dim = patch_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.max_latent_len = max_latent_len
        self.num_patches = num_patches

        self.patch_proj = (
            nn.Identity() if patch_dim == latent_dim else nn.Linear(patch_dim, latent_dim)
        )
        # Patch position embedding — DINOv3 has its own, but we add a small
        # learnable one in the internal latent space to let the model re-map
        # spatial layout in its own coordinate frame.
        self.patch_pos = nn.Parameter(torch.zeros(1, num_patches, latent_dim))
        nn.init.trunc_normal_(self.patch_pos, std=0.02)

        # DETR-style latent query embeddings.
        self.latent_queries = nn.Parameter(torch.randn(1, max_latent_len, latent_dim) * 0.02)
        self.latent_pos = nn.Parameter(torch.zeros(1, max_latent_len, latent_dim))
        nn.init.trunc_normal_(self.latent_pos, std=0.02)

        self.blocks = nn.ModuleList(
            [
                MixedAttentionBlock(latent_dim, num_heads, ffn_dim, dropout=dropout)
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(latent_dim)

        # Register the attention mask as a non-persistent buffer so it follows
        # the module across .to(device) and .cuda() calls. persistent=False
        # keeps it out of the state_dict (it's a deterministic function of
        # N and T, not learned weight).
        self.register_buffer(
            "attn_mask",
            build_attention_mask(num_patches, max_latent_len, torch.device("cpu")),
            persistent=False,
        )

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """
        patches: (B, N, patch_dim)
        returns: (B, T, latent_dim) — latent hidden states.
        """
        B, N, _ = patches.shape
        assert N == self.num_patches, f"expected {self.num_patches} patches, got {N}"

        v = self.patch_proj(patches) + self.patch_pos  # (B, N, D)
        z = self.latent_queries.expand(B, -1, -1) + self.latent_pos  # (B, T, D)
        x = torch.cat([v, z], dim=1)  # (B, N+T, D)

        # attn_mask is already on the correct device via register_buffer.
        mask = self.attn_mask

        for block in self.blocks:
            x = block(x, attn_mask=mask)
        x = self.norm(x)

        latent_hidden = x[:, N:, :]  # (B, T, D)
        return latent_hidden

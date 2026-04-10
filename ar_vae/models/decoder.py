"""Transformer decoder that maps gated latent tokens back to pixels."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class CrossAttention(nn.Module):
    """Multi-head cross-attention — queries attend to latent key/values."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=True)
        self.dropout_p = dropout

    def forward(self, queries: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        B, Lq, D = queries.shape
        Lk = context.shape[1]
        q = self.q_proj(queries).reshape(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(context).reshape(B, Lk, 2, self.num_heads, self.head_dim)
        kv = kv.permute(2, 0, 3, 1, 4)  # (2, B, H, Lk, Dh)
        k, v = kv[0], kv[1]
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout_p if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(B, Lq, D)
        return self.out_proj(out)


class SelfAttention(nn.Module):
    """Standard bidirectional multi-head self-attention."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.dropout_p = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout_p if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(B, L, D)
        return self.proj(out)


class DecoderBlock(nn.Module):
    """Pre-LN block: cross-attn -> self-attn -> FFN."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm_cross = nn.LayerNorm(dim)
        self.norm_ctx = nn.LayerNorm(dim)
        self.cross_attn = CrossAttention(dim, num_heads, dropout=dropout)

        self.norm_self = nn.LayerNorm(dim)
        self.self_attn = SelfAttention(dim, num_heads, dropout=dropout)

        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, queries: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        queries = queries + self.cross_attn(self.norm_cross(queries), self.norm_ctx(context))
        queries = queries + self.self_attn(self.norm_self(queries))
        queries = queries + self.mlp(self.norm_mlp(queries))
        return queries


class PixelDecoder(nn.Module):
    """Turn (B, T, latent_dim) latent tokens back into (B, 3, H, W)."""

    def __init__(
        self,
        latent_dim: int = 768,
        decoder_dim: int = 768,
        num_layers: int = 8,
        num_heads: int = 12,
        num_patches: int = 196,
        patch_size: int = 16,
        ffn_dim: int = 3072,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.decoder_dim = decoder_dim
        self.grid_size = int(math.isqrt(num_patches))
        assert self.grid_size * self.grid_size == num_patches, (
            f"num_patches={num_patches} must be a perfect square"
        )

        # Project latent into the decoder's internal dim (identity by default).
        self.latent_in = (
            nn.Identity() if latent_dim == decoder_dim else nn.Linear(latent_dim, decoder_dim)
        )

        # Learnable position queries — one per output patch.
        self.pos_queries = nn.Parameter(torch.zeros(1, num_patches, decoder_dim))
        nn.init.trunc_normal_(self.pos_queries, std=0.02)

        self.blocks = nn.ModuleList(
            [
                DecoderBlock(decoder_dim, num_heads, ffn_dim, dropout=dropout)
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(decoder_dim)

        # Pixel head — single linear (no non-linearity) as per spec.
        self.pixel_head = nn.Linear(decoder_dim, patch_size * patch_size * 3)

    def forward(self, z_tilde: torch.Tensor) -> torch.Tensor:
        """
        z_tilde: (B, T, latent_dim) — gated latent tokens.
        returns: (B, 3, H, W) with H = W = grid_size * patch_size
        """
        B = z_tilde.shape[0]
        context = self.latent_in(z_tilde)  # (B, T, decoder_dim)
        queries = self.pos_queries.expand(B, -1, -1).contiguous()  # (B, N, D)

        for block in self.blocks:
            queries = block(queries, context)

        queries = self.norm(queries)
        pixel_tokens = self.pixel_head(queries)  # (B, N, p*p*3)

        # (B, N, p*p*3) -> (B, 3, grid*p, grid*p)
        x_hat = rearrange(
            pixel_tokens,
            "b (gh gw) (ph pw c) -> b c (gh ph) (gw pw)",
            gh=self.grid_size,
            gw=self.grid_size,
            ph=self.patch_size,
            pw=self.patch_size,
            c=3,
        )
        return x_hat

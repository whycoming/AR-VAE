"""DINOv3 ViT-B/16 wrapper (frozen)."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class DINOv3Encoder(nn.Module):
    """Frozen DINOv3 ViT-B/16 patch-feature extractor.

    Input:  (B, 3, 224, 224)
    Output: (B, 196, 768) — patch tokens only (CLS / register tokens dropped)

    The module loads weights from HuggingFace by default. For offline /
    resource-limited environments (e.g. no network, no GPU weights on disk),
    pass ``use_mock=True`` to build a lightweight randomly-initialised stand-in
    that matches the output shape and dtype. This is only intended for unit
    tests — it must never be used for real training.
    """

    def __init__(
        self,
        model_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        num_prefix_tokens: int = 5,
        patch_dim: int = 768,
        num_patches: int = 196,
        use_mock: bool = False,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.num_prefix_tokens = num_prefix_tokens
        self.patch_dim = patch_dim
        self.num_patches = num_patches
        self.use_mock = use_mock

        if use_mock:
            self.backbone: Optional[nn.Module] = _MockDINOv3(
                patch_dim=patch_dim, num_patches=num_patches
            )
        else:
            self.backbone = self._load_hf_backbone(model_name)

        # Freeze every parameter — DINOv3 is never trained here.
        if self.backbone is not None:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _load_hf_backbone(model_name: str) -> nn.Module:
        """Lazy HuggingFace load so the import does not break offline envs."""
        from transformers import AutoModel  # type: ignore

        model = AutoModel.from_pretrained(model_name)
        return model

    def train(self, mode: bool = True):  # noqa: D401 - override nn.Module
        """Always keep the backbone in eval mode (disables dropout)."""
        super().train(mode)
        if self.backbone is not None:
            self.backbone.eval()
        return self

    # ---------------------------------------------------------------- forward
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return patch tokens only.

        x: (B, 3, H, W) — already normalised with ImageNet mean/std.
        Returns: (B, num_patches, patch_dim)
        """
        assert self.backbone is not None
        if self.use_mock:
            return self.backbone(x)

        outputs = self.backbone(pixel_values=x)
        hidden = outputs.last_hidden_state  # (B, 1+num_reg+N, D)
        expected = self.num_prefix_tokens + self.num_patches
        # Hard fail if the backbone returns an unexpected number of tokens —
        # e.g. wrong DINOv3 variant (ViT-S vs ViT-B have different register
        # token counts). Silent slicing would drop real patch tokens.
        assert hidden.shape[1] == expected, (
            f"DINOv3 returned {hidden.shape[1]} tokens, expected "
            f"{self.num_prefix_tokens} prefix + {self.num_patches} patch "
            f"= {expected}. Check num_prefix_tokens for the chosen model."
        )
        patches = hidden[:, self.num_prefix_tokens:, :]
        # HuggingFace transformers can upcast intermediate activations to
        # fp32 under autocast. Downstream layers expect the same dtype as
        # the input, so cast back explicitly.
        return patches.to(x.dtype)


class _MockDINOv3(nn.Module):
    """Tiny deterministic stand-in for DINOv3 used in offline tests.

    Architecture: a single conv projecting (3, H, W) -> (patch_dim, H/16, W/16),
    then flatten. The weights are random but frozen; this is *only* for shape /
    gradient checks, never for actual training.
    """

    def __init__(self, patch_dim: int = 768, num_patches: int = 196) -> None:
        super().__init__()
        self.patch_dim = patch_dim
        self.num_patches = num_patches
        self.proj = nn.Conv2d(3, patch_dim, kernel_size=16, stride=16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.proj(x)  # (B, D, H/16, W/16)
        b, d, h, w = feats.shape
        feats = feats.flatten(2).transpose(1, 2)  # (B, N, D)
        if feats.shape[1] != self.num_patches:
            # Pad / crop so the test harness stays happy for odd image sizes.
            if feats.shape[1] < self.num_patches:
                pad = feats.new_zeros(b, self.num_patches - feats.shape[1], d)
                feats = torch.cat([feats, pad], dim=1)
            else:
                feats = feats[:, : self.num_patches]
        return feats

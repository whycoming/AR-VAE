"""Perceptual loss.

Primary path: the real ``lpips`` package (AlexNet / VGG feature distances).
Fallback: a tiny deterministic L2-on-random-features loss, so unit tests can
run on machines without the lpips package installed. The fallback must never
be used for real training — it is signalled by ``loss.is_fallback``.

LPIPS expects inputs in [-1, 1]. Callers should pass images already mapped to
that range (see ``imagenet_denormalize_to_unit``).
"""
from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def imagenet_denormalize_to_unit(x: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) ImageNet-normalised -> [-1, 1] range for LPIPS."""
    mean = torch.tensor(_IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    x_01 = x * std + mean           # back to [0, 1]
    x_11 = x_01.clamp(0, 1) * 2 - 1  # to [-1, 1]
    return x_11


class PerceptualLoss(nn.Module):
    """LPIPS wrapper.

    Args:
        net: which LPIPS backbone — ``"vgg"`` (default, the standard choice for
            generative training: VQ-GAN, StyleGAN, etc. give it stronger
            gradients than AlexNet) or ``"alex"`` (faster, weaker).
        assume_unit_range: if True, callers promise inputs are already in
            [-1, 1] and the ImageNet de-normalisation is skipped.
        strict: if True (recommended for training), raise ImportError when the
            ``lpips`` package is missing instead of silently falling back.
            Tests pass ``strict=False`` to enable the deterministic surrogate.
    """

    def __init__(
        self,
        net: str = "vgg",
        assume_unit_range: bool = False,
        strict: bool = True,
    ) -> None:
        super().__init__()
        self.assume_unit_range = assume_unit_range
        self.is_fallback = False
        self._impl: nn.Module
        try:
            import lpips  # type: ignore

            self._impl = lpips.LPIPS(net=net, verbose=False)
            for p in self._impl.parameters():
                p.requires_grad = False
            self._impl.eval()
        except ImportError as exc:
            if strict:
                raise ImportError(
                    "PerceptualLoss(strict=True) requires the `lpips` package. "
                    "Install with `pip install lpips`, or pass strict=False "
                    "to enable the test-only fallback."
                ) from exc
            warnings.warn(
                "`lpips` package not available — PerceptualLoss falls back to a "
                "deterministic feature-based L2 surrogate. This is only OK for "
                "code tests; install lpips before real training.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._impl = _FallbackPerceptual()
            self.is_fallback = True

    def train(self, mode: bool = True):  # noqa: D401
        """Keep the LPIPS backbone in eval mode regardless of parent state.

        LPIPS contains BatchNorm + dropout layers (especially the ``vgg``
        variant); switching them to train mode would corrupt the perceptual
        distance and the running stats.
        """
        super().train(mode)
        self._impl.eval()
        return self

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self.assume_unit_range:
            pred = imagenet_denormalize_to_unit(pred)
            target = imagenet_denormalize_to_unit(target)
        if self.is_fallback:
            return self._impl(pred, target)
        # lpips returns (B, 1, 1, 1)
        return self._impl(pred, target).view(-1)


class _FallbackPerceptual(nn.Module):
    """Extremely lightweight perceptual surrogate.

    A frozen single 3x3 conv with deterministic random weights projects both
    images to a 32-channel feature map; the loss is L2 distance in that space.
    This is *only* for tests — it has no semantic structure.
    """

    def __init__(self) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(0)
        conv = nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False)
        with torch.no_grad():
            conv.weight.copy_(torch.randn(conv.weight.shape, generator=gen) * 0.1)
        for p in conv.parameters():
            p.requires_grad = False
        self.conv = conv
        self.eval()

    def train(self, mode: bool = True):  # noqa: D401
        super().train(mode)
        self.conv.eval()
        return self

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        f_pred = self.conv(pred)
        f_target = self.conv(target)
        return F.mse_loss(f_pred, f_target, reduction="none").mean(dim=(1, 2, 3))

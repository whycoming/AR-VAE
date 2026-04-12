"""Guardrails for train/eval config to avoid accidental no-LPIPS runs."""
from __future__ import annotations

import pytest

from ar_vae.eval import should_compute_lpips
from ar_vae.train import validate_loss_config


def test_validate_loss_config_rejects_no_lpips_by_default() -> None:
    with pytest.raises(ValueError, match="lpips_weight <= 0"):
        validate_loss_config({"lpips_weight": 0.0, "strict_lpips": False})


def test_validate_loss_config_allows_explicit_no_lpips_ablation() -> None:
    warnings = validate_loss_config(
        {"lpips_weight": 0.0, "strict_lpips": False},
        allow_no_lpips=True,
    )
    assert any("Perceptual loss is disabled" in msg for msg in warnings)


def test_validate_loss_config_warns_on_non_strict_lpips() -> None:
    warnings = validate_loss_config(
        {"lpips_weight": 1.0, "strict_lpips": False},
        allow_no_lpips=False,
    )
    assert any("strict_lpips is false" in msg for msg in warnings)


def test_should_compute_lpips_defaults_to_loss_weight() -> None:
    assert should_compute_lpips({"loss": {"lpips_weight": 1.0}}, None) is True
    assert should_compute_lpips({"loss": {"lpips_weight": 0.0}}, None) is False


def test_should_compute_lpips_honours_cli_override() -> None:
    cfg = {"loss": {"lpips_weight": 0.0}}
    assert should_compute_lpips(cfg, True) is True
    assert should_compute_lpips(cfg, False) is False

"""Smoke + contract tests for the TensorBoard logger.

The contract is: every 0-d scalar tensor that ``ARVAELoss.forward`` puts in
its output dict must end up as a TB scalar. The previous logger had a
hardcoded whitelist that fell out of sync with the loss (``rate_penalty`` /
``lam`` instead of ``length_penalty`` / ``beta``), silently dropping the
headline diagnostics. The contract test prevents a recurrence.
"""
from __future__ import annotations

from pathlib import Path

import torch

from ar_vae.utils.tb_logger import TensorBoardLogger


# Mirror of the keys ARVAELoss.forward currently emits as 0-d scalars.
# When the loss output dict changes, update this set in lockstep.
_LOSS_SCALAR_KEYS = {
    "total",
    "distortion",
    "distortion_matryoshka",
    "l1",
    "lpips",
    "l1_matryoshka",
    "lpips_matryoshka",
    "avg_length",
    "length_dev",
    "length_penalty",
    "beta",
    "matryoshka_k",
    "target_length",
    "in_warmup",
}


def _fake_loss_metrics() -> dict[str, object]:
    """Dict shaped like ``ARVAELoss.forward`` output with concrete values."""
    return {
        "total": torch.tensor(1.23),
        "distortion": torch.tensor(0.6),
        "distortion_matryoshka": torch.tensor(0.55),
        "l1": torch.tensor(0.4),
        "lpips": torch.tensor(0.2),
        "l1_matryoshka": torch.tensor(0.38),
        "lpips_matryoshka": torch.tensor(0.17),
        "avg_length": torch.tensor(5.5),
        "length_dev": torch.tensor(-2.5),
        "length_penalty": torch.tensor(0.275),
        "beta": torch.tensor(0.05),
        "matryoshka_k": torch.tensor(3),
        "target_length": torch.tensor(8.0),
        "in_warmup": torch.tensor(0.0),
        # nested dict — must be ignored by the scalar loop
        "model_out": {"gates": torch.linspace(1, 0, 8).unsqueeze(0).expand(4, -1).contiguous()},
    }


def _capture_scalar_tags(logger: TensorBoardLogger) -> list[str]:
    """Wrap the writer so every add_scalar call is recorded."""
    captured: list[str] = []
    real_add_scalar = logger.writer.add_scalar

    def hook(tag, value, *args, **kwargs):  # noqa: ANN001 - signature passthrough
        captured.append(tag)
        return real_add_scalar(tag, value, *args, **kwargs)

    logger.writer.add_scalar = hook  # type: ignore[method-assign]
    return captured


def test_tb_logger_roundtrip(tmp_path: Path) -> None:
    """Smoke: feeding a realistic metrics dict produces an event file."""
    logger = TensorBoardLogger(tmp_path)
    try:
        loss_metrics = _fake_loss_metrics()
        logger.log_step(
            step=0,
            loss_metrics=loss_metrics,
            model_out=loss_metrics["model_out"],  # type: ignore[arg-type]
            lr=1e-4,
        )

        x = torch.randn(4, 3, 32, 32)
        x_hat = torch.randn(4, 3, 32, 32)
        logger.log_image_grid("recon", x=x, x_hat=x_hat, step=0)
    finally:
        logger.close()

    events = list(tmp_path.glob("events.out.tfevents.*"))
    assert events, "no tensorboard event file was written"


def test_log_step_emits_every_loss_scalar(tmp_path: Path) -> None:
    """Contract: every 0-d tensor in loss_metrics lands in TB as a scalar."""
    logger = TensorBoardLogger(tmp_path)
    captured = _capture_scalar_tags(logger)
    try:
        loss_metrics = _fake_loss_metrics()
        logger.log_step(
            step=0,
            loss_metrics=loss_metrics,
            model_out=loss_metrics["model_out"],  # type: ignore[arg-type]
            lr=1e-4,
        )
    finally:
        logger.close()

    captured_set = set(captured)
    expected_loss_tags = {f"train/{k}" for k in _LOSS_SCALAR_KEYS}
    missing = expected_loss_tags - captured_set
    assert not missing, f"TB logger dropped scalar metrics: {missing}"

    # Non-scalar entries must NOT show up as scalar tags.
    assert "train/model_out" not in captured_set

    # Sanity: the gate-derived diagnostics from CLAUDE.md must be present.
    assert "train/gate_std" in captured_set
    assert "train/gate_mean" in captured_set
    assert "train/lr" in captured_set


def test_log_step_skips_non_tensor_and_multidim(tmp_path: Path) -> None:
    """Defensive: dicts, python scalars and shaped tensors must be skipped."""
    logger = TensorBoardLogger(tmp_path)
    captured = _capture_scalar_tags(logger)
    try:
        loss_metrics = {
            "total": torch.tensor(1.0),               # scalar tensor — kept
            "history": torch.zeros(10),               # 1-d tensor — skipped
            "config": {"foo": 1},                     # dict — skipped
            "raw_lr": 1e-4,                           # python float — skipped
        }
        logger.log_step(step=0, loss_metrics=loss_metrics)
    finally:
        logger.close()

    captured_set = set(captured)
    assert "train/total" in captured_set
    assert "train/history" not in captured_set
    assert "train/config" not in captured_set
    assert "train/raw_lr" not in captured_set

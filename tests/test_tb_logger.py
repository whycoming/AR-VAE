"""Smoke test for the TensorBoard logger."""
from __future__ import annotations

from pathlib import Path

import torch

from ar_vae.utils.tb_logger import TensorBoardLogger


def test_tb_logger_roundtrip(tmp_path: Path) -> None:
    logger = TensorBoardLogger(tmp_path)
    try:
        # Fake loss / model outputs
        loss_metrics = {
            "total": torch.tensor(1.23),
            "l1": torch.tensor(0.4),
            "lpips": torch.tensor(0.2),
            "recon_main": torch.tensor(0.6),
            "recon_matryoshka": torch.tensor(0.7),
            "avg_length": torch.tensor(5.5),
            "beta": torch.tensor(0.1),
            "length_penalty": torch.tensor(-0.05),
        }
        model_out = {
            "gates": torch.linspace(1, 0, 8).unsqueeze(0).expand(4, -1).contiguous(),
        }
        logger.log_step(step=0, loss_metrics=loss_metrics, model_out=model_out, lr=1e-4)

        # image grid
        x = torch.randn(4, 3, 32, 32)
        x_hat = torch.randn(4, 3, 32, 32)
        logger.log_image_grid("recon", x=x, x_hat=x_hat, step=0)
    finally:
        logger.close()

    # SummaryWriter should have produced at least one event file.
    events = list(tmp_path.glob("events.out.tfevents.*"))
    assert events, "no tensorboard event file was written"

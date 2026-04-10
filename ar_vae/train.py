"""Training entrypoint for AR-VAE."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.optim.lr_scheduler import LambdaLR

from .data import build_dataloader
from .losses import ARVAELoss
from .models import ARVAE
from .models.ar_vae import ARVAEConfig
from .utils import MetricLogger, TensorBoardLogger, save_checkpoint, setup_logger


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def cosine_warmup(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def build_optimizer(model: ARVAE, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    params = model.trainable_parameters()
    return torch.optim.AdamW(
        params,
        lr=cfg["optim"]["lr"],
        betas=tuple(cfg["optim"].get("betas", (0.9, 0.95))),
        weight_decay=cfg["optim"]["weight_decay"],
    )


def train(cfg_path: str, use_mock_encoder: bool = False, synthetic_data: bool = False) -> None:
    cfg = load_yaml(cfg_path)
    logger = setup_logger()
    logger.info(f"Loaded config from {cfg_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["train"].get("seed", 42))

    # ---- model / loss ------------------------------------------------------
    model_cfg_dict = dict(cfg["model"])
    model_cfg_dict["use_mock_encoder"] = use_mock_encoder
    model_cfg = ARVAEConfig.from_dict(model_cfg_dict)
    model = ARVAE(model_cfg).to(device)
    logger.info(f"Trainable params: {model.num_trainable_parameters():,}")

    loss_cfg = cfg["loss"]
    loss_fn = ARVAELoss(
        target_length=loss_cfg["target_length"],
        lpips_weight=loss_cfg["lpips_weight"],
        beta_init=loss_cfg["beta_init"],
        beta_lr=loss_cfg["beta_lr"],
        beta_max=loss_cfg["beta_max"],
        matryoshka_weight=loss_cfg["matryoshka_weight"],
        max_latent_len=cfg["model"]["max_latent_len"],
        lpips_net=loss_cfg.get("lpips_net", "vgg"),
        strict_lpips=loss_cfg.get("strict_lpips", True),
    ).to(device)

    # ---- data --------------------------------------------------------------
    loader = build_dataloader(
        data_root=cfg["data"].get("data_root"),
        split="train",
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        image_size=cfg["data"]["image_size"],
        synthetic_fallback=synthetic_data,
    )

    # ---- optimizer ---------------------------------------------------------
    optimizer = build_optimizer(model, cfg)
    warmup_steps = cfg["optim"]["warmup_steps"]
    total_steps = cfg["optim"]["total_steps"]
    assert total_steps > warmup_steps, (
        f"total_steps ({total_steps}) must be greater than warmup_steps ({warmup_steps})"
    )
    scheduler = LambdaLR(
        optimizer, lr_lambda=lambda s: cosine_warmup(s, warmup_steps, total_steps)
    )

    precision = cfg["train"].get("precision", "bf16")
    autocast_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    use_autocast = device.type == "cuda" and autocast_dtype != torch.float32

    output_dir = Path(cfg["train"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = Path(cfg["train"].get("tb_dir", output_dir / "tb"))

    metric_logger = MetricLogger(logger=logger, window=cfg["train"]["log_every"])
    tb_logger = TensorBoardLogger(tb_dir)
    logger.info(f"TensorBoard: {tb_dir}")

    image_log_every = int(cfg["train"].get("image_log_every", 500))

    # ---- loop --------------------------------------------------------------
    step = 0
    model.train()
    try:
        while step < total_steps:
            for batch in loader:
                if step >= total_steps:
                    break
                x = batch.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                if use_autocast:
                    with torch.amp.autocast(device_type="cuda", dtype=autocast_dtype):
                        metrics = loss_fn(model, x, train=True)
                else:
                    metrics = loss_fn(model, x, train=True)

                metrics["total"].backward()
                torch.nn.utils.clip_grad_norm_(
                    model.trainable_parameters(), cfg["optim"]["grad_clip"]
                )
                optimizer.step()
                scheduler.step()

                current_lr = scheduler.get_last_lr()[0]
                metric_logger.update(
                    total=metrics["total"],
                    l1=metrics["l1"],
                    lpips=metrics["lpips"],
                    recon_main=metrics["recon_main"],
                    recon_matryoshka=metrics["recon_matryoshka"],
                    avg_length=metrics["avg_length"],
                    beta=metrics["beta"],
                    lr=torch.tensor(current_lr),
                )

                # TensorBoard: log every step so curves are smooth. Gate
                # histograms and gate_std are derived from the forward output
                # that ARVAELoss already produced, so there is no extra work.
                tb_logger.log_step(
                    step=step,
                    loss_metrics=metrics,
                    model_out=metrics.get("model_out"),
                    lr=current_lr,
                )

                # Periodic reconstruction image grid for visual inspection.
                if image_log_every > 0 and step % image_log_every == 0:
                    model_out = metrics.get("model_out")
                    if model_out is not None and "x_hat" in model_out:
                        tb_logger.log_image_grid(
                            tag="train/reconstructions",
                            x=x,
                            x_hat=model_out["x_hat"],
                            step=step,
                        )

                if step % cfg["train"]["log_every"] == 0:
                    metric_logger.log(step)
                if step > 0 and step % cfg["train"]["save_every"] == 0:
                    save_checkpoint(
                        output_dir / f"ckpt_{step}.pt",
                        model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        step=step,
                    )
                step += 1

        save_checkpoint(output_dir / "ckpt_final.pt", model, optimizer, scheduler, step)
        logger.info("Training finished.")
    finally:
        tb_logger.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="ar_vae/configs/default.yaml")
    parser.add_argument("--mock-encoder", action="store_true")
    parser.add_argument("--synthetic-data", action="store_true")
    args = parser.parse_args()
    train(args.config, use_mock_encoder=args.mock_encoder, synthetic_data=args.synthetic_data)


if __name__ == "__main__":
    main()

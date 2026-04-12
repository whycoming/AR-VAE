"""Training entrypoint for AR-VAE."""
from __future__ import annotations

import argparse
import logging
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
from .utils import (
    MetricLogger,
    TensorBoardLogger,
    load_checkpoint,
    save_checkpoint,
    setup_logger,
)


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


def _try_build_val_loader(
    cfg: dict[str, Any],
    *,
    synthetic_data: bool,
    logger: logging.Logger,
):
    """Best-effort val loader. Returns None if no val split is reachable.

    A missing val split is not fatal — it just disables periodic validation.
    """
    try:
        return build_dataloader(
            data_root=cfg["data"].get("data_root"),
            split="val",
            batch_size=cfg["data"]["batch_size"],
            num_workers=max(1, cfg["data"]["num_workers"] // 2),
            image_size=cfg["data"]["image_size"],
            synthetic_fallback=synthetic_data,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.warning(
            f"No val split available ({exc.__class__.__name__}: {exc}). "
            "Periodic validation will be skipped."
        )
        return None


@torch.no_grad()
def run_validation(
    model: ARVAE,
    loss_fn: ARVAELoss,
    val_loader,
    device: torch.device,
    *,
    autocast_dtype: torch.dtype,
    use_autocast: bool,
    max_batches: int,
) -> dict[str, float]:
    """Small validation pass: averaged val/l1, val/lpips, val/avg_length, val/gate_std."""
    model.eval()
    sums: dict[str, float] = {"l1": 0.0, "lpips": 0.0, "avg_length": 0.0, "gate_std": 0.0}
    batches = 0
    try:
        for batch in val_loader:
            if batches >= max_batches:
                break
            x = batch.to(device, non_blocking=True)
            if use_autocast:
                with torch.amp.autocast(device_type="cuda", dtype=autocast_dtype):
                    metrics = loss_fn(model, x, train=False)
            else:
                metrics = loss_fn(model, x, train=False)
            sums["l1"] += float(metrics["l1"].item())
            sums["lpips"] += float(metrics["lpips"].item())
            sums["avg_length"] += float(metrics["avg_length"].item())
            model_out = metrics.get("model_out")
            if model_out is not None and "gates" in model_out:
                sums["gate_std"] += float(model_out["gates"].sum(dim=1).std().item())
            batches += 1
    finally:
        model.train()
    if batches == 0:
        return {}
    return {k: v / batches for k, v in sums.items()}


def _rotate_checkpoints(output_dir: Path, keep_last: int) -> None:
    """Keep only the most recent ``keep_last`` step-numbered checkpoints.

    The ``ckpt_final.pt`` checkpoint is never touched.
    """
    if keep_last <= 0:
        return
    step_ckpts = sorted(
        (p for p in output_dir.glob("ckpt_*.pt") if p.name != "ckpt_final.pt"),
        key=lambda p: int(p.stem.split("_")[1]) if p.stem.split("_")[1].isdigit() else -1,
    )
    if len(step_ckpts) <= keep_last:
        return
    for old in step_ckpts[:-keep_last]:
        try:
            old.unlink()
        except OSError:
            pass


class LengthWatchdog:
    """Warn (rate-limited) if avg_length stays far from target while beta is pinned at 0.

    This catches the stage-1 silent failure mode where the run completed
    200k steps with the dual variable never participating.
    """

    def __init__(
        self,
        target_length: float,
        warmup_steps: int,
        tol: float,
        logger: logging.Logger,
        warn_every: int = 5000,
    ) -> None:
        self.target_length = float(target_length)
        self.warmup_steps = int(warmup_steps)
        self.tol = float(tol)
        self.logger = logger
        self.warn_every = int(warn_every)
        self.ema: float | None = None
        self.ema_alpha = 0.99
        self._last_warned: int = -10**9

    def update(self, avg_length: float) -> None:
        if self.ema is None:
            self.ema = float(avg_length)
        else:
            self.ema = self.ema_alpha * self.ema + (1.0 - self.ema_alpha) * float(avg_length)

    def maybe_warn(self, step: int, beta: float) -> None:
        if self.ema is None or step < self.warmup_steps:
            return
        rel = abs(self.ema - self.target_length) / max(1e-6, self.target_length)
        if rel <= self.tol:
            return
        if beta > 1e-6:
            return  # beta is doing its job
        if step - self._last_warned < self.warn_every:
            return
        self._last_warned = step
        self.logger.warning(
            f"[length-watchdog] step={step} ema_avg_length={self.ema:.3f} "
            f"target={self.target_length:.3f} rel_dev={rel:.2f} beta={beta:.3e}. "
            "Lagrangian dual variable is inactive — the run is effectively "
            "unconstrained on length. Consider lowering target_length or "
            "matryoshka_weight."
        )


def validate_loss_config(
    loss_cfg: dict[str, Any],
    *,
    allow_no_lpips: bool = False,
) -> list[str]:
    """Validate loss-related config and return non-fatal warnings."""
    warnings: list[str] = []
    lpips_weight = float(loss_cfg.get("lpips_weight", 0.0))
    strict_lpips = bool(loss_cfg.get("strict_lpips", True))

    if lpips_weight <= 0.0:
        if not allow_no_lpips:
            raise ValueError(
                "lpips_weight <= 0 disables perceptual loss entirely. "
                "Pass --allow-no-lpips only for explicit ablations/smoke runs."
            )
        warnings.append(
            "Perceptual loss is disabled (lpips_weight <= 0). "
            "This run is an ablation/smoke run, not a full VGG-LPIPS training run."
        )

    if strict_lpips is False and lpips_weight > 0.0:
        warnings.append(
            "strict_lpips is false while lpips_weight > 0. The run may silently "
            "fall back if LPIPS is unavailable; use strict_lpips: true for formal runs."
        )

    return warnings


def train(
    cfg_path: str,
    use_mock_encoder: bool = False,
    synthetic_data: bool = False,
    resume: str | None = None,
    allow_no_lpips: bool = False,
) -> None:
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
    for warning in validate_loss_config(loss_cfg, allow_no_lpips=allow_no_lpips):
        logger.warning(warning)
    loss_fn = ARVAELoss(
        target_length=loss_cfg["target_length"],
        lpips_weight=loss_cfg["lpips_weight"],
        beta_init=loss_cfg["beta_init"],
        beta_lr=loss_cfg["beta_lr"],
        beta_max=loss_cfg["beta_max"],
        matryoshka_weight=loss_cfg["matryoshka_weight"],
        max_latent_len=cfg["model"]["max_latent_len"],
        quadratic_weight=loss_cfg.get("quadratic_weight", 0.1),
        diversity_weight=loss_cfg.get("diversity_weight", 0.0),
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
    val_loader = _try_build_val_loader(cfg, synthetic_data=synthetic_data, logger=logger)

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
    eval_every = int(cfg["train"].get("eval_every", 0))
    eval_max_batches = int(cfg["train"].get("eval_max_batches", 20))
    keep_last_ckpts = int(cfg["train"].get("keep_last_checkpoints", 0))

    watchdog = LengthWatchdog(
        target_length=float(loss_cfg["target_length"]),
        warmup_steps=int(cfg["train"].get("watchdog_warmup_steps", 5000)),
        tol=float(cfg["train"].get("watchdog_length_tol", 0.5)),
        logger=logger,
    )

    # ---- loop --------------------------------------------------------------
    step = 0
    if resume is not None:
        payload = load_checkpoint(
            resume,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            map_location=device,
        )
        step = int(payload.get("step", 0))
        logger.info(f"Resumed from {resume} at step={step}")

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
                    length_penalty_quad=metrics["length_penalty_quad"],
                    length_var=metrics["length_var"],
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

                # length / dual-variable watchdog ----------------------------
                watchdog.update(float(metrics["avg_length"].item()))
                watchdog.maybe_warn(step, float(metrics["beta"].item()))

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
                    _rotate_checkpoints(output_dir, keep_last_ckpts)

                # periodic validation pass ------------------------------------
                if (
                    val_loader is not None
                    and eval_every > 0
                    and step > 0
                    and step % eval_every == 0
                ):
                    val_metrics = run_validation(
                        model,
                        loss_fn,
                        val_loader,
                        device,
                        autocast_dtype=autocast_dtype,
                        use_autocast=use_autocast,
                        max_batches=eval_max_batches,
                    )
                    if val_metrics:
                        tb_logger.log_scalars(val_metrics, step=step, prefix="val/")
                        logger.info(
                            "val | step={} | ".format(step)
                            + " | ".join(f"{k}={v:.4f}" for k, v in val_metrics.items())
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
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--allow-no-lpips",
        action="store_true",
        help="Allow runs with lpips_weight <= 0. Use only for ablations or smoke tests.",
    )
    args = parser.parse_args()
    train(
        args.config,
        use_mock_encoder=args.mock_encoder,
        synthetic_data=args.synthetic_data,
        resume=args.resume,
        allow_no_lpips=args.allow_no_lpips,
    )


if __name__ == "__main__":
    main()

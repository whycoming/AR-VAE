"""Evaluation utilities: quality-vs-length curve, adaptivity check, shuffle test."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from .data import build_dataloader
from .losses.perceptual import PerceptualLoss
from .models import ARVAE
from .models.ar_vae import ARVAEConfig
from .utils import (
    load_checkpoint,
    plot_gate_distribution,
    plot_per_image_gate_curves,
    plot_quality_vs_length,
    plot_reconstruction_grid,
    setup_logger,
)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def should_compute_lpips(cfg: dict[str, Any], with_lpips: bool | None) -> bool:
    """Resolve eval LPIPS behavior from CLI override and config."""
    if with_lpips is not None:
        return with_lpips
    return float(cfg["loss"].get("lpips_weight", 0.0)) > 0.0


def psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = F.mse_loss(pred, target, reduction="none").mean(dim=(1, 2, 3))
    return 10.0 * torch.log10(1.0 / (mse + 1e-10))


@torch.no_grad()
def reconstruction_curve(
    model: ARVAE,
    loader: DataLoader,
    device: torch.device,
    prefix_lens: list[int],
    perceptual: PerceptualLoss | None = None,
) -> dict[int, dict[str, float]]:
    """Mean reconstruction metrics per prefix length."""
    model.eval()
    totals: dict[int, dict[str, float]] = {k: {"l1": 0.0, "psnr": 0.0, "lpips": 0.0} for k in prefix_lens}
    counts = 0
    for batch in loader:
        x = batch.to(device)
        counts += x.shape[0]
        for k in prefix_lens:
            out = model(x, prefix_len=k)
            x_hat = out["x_hat"]
            totals[k]["l1"] += F.l1_loss(x_hat, x, reduction="none").mean(dim=(1, 2, 3)).sum().item()
            totals[k]["psnr"] += psnr(x_hat, x).sum().item()
            if perceptual is not None:
                totals[k]["lpips"] += perceptual(x_hat, x).sum().item()
    return {k: {m: v / max(1, counts) for m, v in d.items()} for k, d in totals.items()}


@torch.no_grad()
def adaptivity_split(
    model: ARVAE,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Split batches into simple/complex halves by patch-feature variance and
    compare mean effective length between the two groups."""
    model.eval()
    simple_lens: list[float] = []
    complex_lens: list[float] = []
    for batch in loader:
        x = batch.to(device)
        patches = model.encoder(x)                       # (B, N, D)
        complexity = patches.var(dim=(1, 2))              # (B,)
        out = model(x)
        eff = out["effective_length"]                    # (B,)
        median = complexity.median()
        simple_mask = complexity <= median
        complex_mask = ~simple_mask
        simple_lens.extend(eff[simple_mask].cpu().tolist())
        complex_lens.extend(eff[complex_mask].cpu().tolist())
    mean_simple = sum(simple_lens) / max(1, len(simple_lens))
    mean_complex = sum(complex_lens) / max(1, len(complex_lens))
    return {
        "mean_length_simple": mean_simple,
        "mean_length_complex": mean_complex,
        "relative_gap": (mean_complex - mean_simple) / max(1e-6, mean_simple),
    }


@torch.no_grad()
def shuffle_test(
    model: ARVAE,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Shuffle latent tokens and compare reconstruction quality against the
    unshuffled baseline. A genuine ordering prior should yield worse quality
    when shuffled."""
    model.eval()
    baseline_l1 = 0.0
    shuffled_l1 = 0.0
    total = 0
    for batch in loader:
        x = batch.to(device)
        out = model(x)
        baseline = out["x_hat"]
        baseline_l1 += F.l1_loss(baseline, x, reduction="none").mean(dim=(1, 2, 3)).sum().item()

        z_tilde = out["z_tilde"]
        perm = torch.randperm(z_tilde.shape[1], device=device)
        shuffled = model.decoder(z_tilde[:, perm])
        shuffled_l1 += F.l1_loss(shuffled, x, reduction="none").mean(dim=(1, 2, 3)).sum().item()
        total += x.shape[0]
    return {
        "baseline_l1": baseline_l1 / max(1, total),
        "shuffled_l1": shuffled_l1 / max(1, total),
        "degradation": (shuffled_l1 - baseline_l1) / max(1, total),
    }


@torch.no_grad()
def build_visualizations(
    model: ARVAE,
    loader: DataLoader,
    device: torch.device,
    curve: dict[int, dict[str, float]],
    output_dir: Path,
    prefix_lens: list[int],
    num_vis_images: int = 8,
) -> None:
    """Render all four plots from CLAUDE.md §评估规范."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    # (1) quality vs length
    plot_quality_vs_length(curve, save_path=output_dir / "quality_vs_length.png")

    # Grab a single batch for the gate / reconstruction plots.
    sample_batch = next(iter(loader)).to(device)
    out = model(sample_batch)

    # (2) gate distribution + (per-image curves)
    plot_gate_distribution(out["gates"], save_path=output_dir / "gate_distribution.png")
    plot_per_image_gate_curves(
        out["gates"], save_path=output_dir / "gate_curves.png"
    )

    # (3) reconstruction grid for a handful of representative images, split
    # simple/complex by patch-feature variance (same proxy as adaptivity_split).
    patches = model.encoder(sample_batch)
    complexity = patches.var(dim=(1, 2))
    half = num_vis_images // 2
    simple_idx = torch.argsort(complexity)[:half]
    complex_idx = torch.argsort(complexity, descending=True)[:half]
    pick = torch.cat([simple_idx, complex_idx])
    subset = sample_batch[pick]

    recons_by_length = {}
    for k in prefix_lens:
        recons_by_length[k] = model(subset, prefix_len=k)["x_hat"]
    plot_reconstruction_grid(
        subset, recons_by_length, save_path=output_dir / "reconstruction_grid.png"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="ar_vae/configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=False)
    parser.add_argument("--mock-encoder", action="store_true")
    parser.add_argument("--synthetic-data", action="store_true")
    parser.add_argument("--output-dir", type=str, default="./outputs/eval")
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip matplotlib visualisation (compute metrics only).",
    )
    parser.add_argument(
        "--with-lpips",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Compute LPIPS during evaluation. By default this follows "
            "loss.lpips_weight > 0 from the config. Use --no-with-lpips to skip "
            "LPIPS and avoid downloading perceptual backbones."
        ),
    )
    args = parser.parse_args()

    logger = setup_logger()
    cfg = load_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_cfg_dict = dict(cfg["model"])
    model_cfg_dict["use_mock_encoder"] = args.mock_encoder
    model = ARVAE(ARVAEConfig.from_dict(model_cfg_dict)).to(device)
    if args.checkpoint is not None:
        load_checkpoint(args.checkpoint, model)

    loader = build_dataloader(
        data_root=cfg["data"].get("data_root"),
        split="val",
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        image_size=cfg["data"]["image_size"],
        synthetic_fallback=args.synthetic_data,
    )

    compute_lpips = should_compute_lpips(cfg, args.with_lpips)
    perceptual = None
    if compute_lpips:
        perceptual = PerceptualLoss(
            net=cfg["loss"].get("lpips_net", "vgg"),
            strict=cfg["loss"].get("strict_lpips", True),
        ).to(device)
        logger.info(f"LPIPS enabled with net={cfg['loss'].get('lpips_net', 'vgg')}")
    else:
        logger.warning("LPIPS disabled for evaluation; lpips metrics will be 0.0.")

    prefix_lens = [1, 2, 4, 8, 16, 32]
    curve = reconstruction_curve(model, loader, device, prefix_lens, perceptual)
    logger.info(f"quality vs length: {curve}")
    logger.info(f"adaptivity: {adaptivity_split(model, loader, device)}")
    logger.info(f"shuffle: {shuffle_test(model, loader, device)}")

    if not args.no_plots:
        build_visualizations(
            model=model,
            loader=loader,
            device=device,
            curve=curve,
            output_dir=Path(args.output_dir),
            prefix_lens=prefix_lens,
        )
        logger.info(f"visualisations written to {args.output_dir}")


if __name__ == "__main__":
    main()

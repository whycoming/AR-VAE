"""ImageNet-100 style dataloader.

Uses ``torchvision.datasets.ImageFolder``: point ``data_root`` at a directory
laid out as
    data_root/
        train/<class>/<image>.jpg
        val/<class>/<image>.jpg

For code-only environments there is also a ``RandomImageDataset`` that
synthesises images of the right shape — useful for smoke tests without any
real data on disk.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder


_DEFAULT_MEAN = (0.485, 0.456, 0.406)
_DEFAULT_STD = (0.229, 0.224, 0.225)


def build_transforms(
    image_size: int = 224,
    train: bool = True,
    mean: tuple[float, float, float] = _DEFAULT_MEAN,
    std: tuple[float, float, float] = _DEFAULT_STD,
) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.Resize(image_size + 32),
                transforms.RandomCrop(image_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(image_size + 32),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class ImageNetSubset(Dataset):
    """Thin wrapper around ImageFolder that returns images only (no labels)."""

    def __init__(self, root: str | Path, transform: Optional[transforms.Compose] = None) -> None:
        self.folder = ImageFolder(str(root), transform=transform)

    def __len__(self) -> int:
        return len(self.folder)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img, _ = self.folder[idx]
        return img


class RandomImageDataset(Dataset):
    """Deterministic synthetic dataset for offline smoke tests."""

    def __init__(self, length: int = 32, image_size: int = 224, seed: int = 0) -> None:
        self.length = length
        self.image_size = image_size
        self.generator = torch.Generator().manual_seed(seed)
        # Pre-sample so DataLoader workers all see the same tensor.
        self.data = torch.randn(length, 3, image_size, image_size, generator=self.generator)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.data[idx]


def build_dataloader(
    data_root: Optional[str | Path],
    split: str = "train",
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    shuffle: Optional[bool] = None,
    synthetic_fallback: bool = False,
    synthetic_length: int = 64,
) -> DataLoader:
    """Build a DataLoader for the train or val split.

    If ``synthetic_fallback=True`` and ``data_root`` is missing/empty, a
    deterministic random dataset is used instead.
    """
    if shuffle is None:
        shuffle = split == "train"

    if data_root is not None:
        split_root = Path(data_root) / split
        if split_root.exists() and any(split_root.iterdir()):
            transform = build_transforms(image_size=image_size, train=(split == "train"))
            dataset: Dataset = ImageNetSubset(split_root, transform=transform)
            return DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=(split == "train"),
                persistent_workers=num_workers > 0,
            )

    if not synthetic_fallback:
        raise FileNotFoundError(
            f"Could not find data at {data_root}/{split} and synthetic_fallback=False"
        )

    dataset = RandomImageDataset(length=synthetic_length, image_size=image_size)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )

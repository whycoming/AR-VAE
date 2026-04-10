"""Minimal training metrics + logging."""
from __future__ import annotations

import logging
import sys
import time
from collections import defaultdict, deque
from typing import Any


def setup_logger(name: str = "ar_vae", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    )
    logger.addHandler(handler)
    logger.propagate = False
    return logger


class SmoothedValue:
    """Track a rolling window and the global average."""

    def __init__(self, window_size: int = 50) -> None:
        self.window = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0

    def update(self, value: float) -> None:
        self.window.append(value)
        self.total += value
        self.count += 1

    @property
    def avg(self) -> float:
        return sum(self.window) / max(1, len(self.window))

    @property
    def global_avg(self) -> float:
        return self.total / max(1, self.count)


class MetricLogger:
    """Very small replacement for wandb / tb — prints and tracks scalars."""

    def __init__(self, logger: logging.Logger | None = None, window: int = 50) -> None:
        self.logger = logger or setup_logger()
        self.meters: dict[str, SmoothedValue] = defaultdict(lambda: SmoothedValue(window))
        self.start_time = time.time()

    def update(self, **kwargs: Any) -> None:
        for name, value in kwargs.items():
            if hasattr(value, "item"):
                value = value.item()
            self.meters[name].update(float(value))

    def log(self, step: int) -> None:
        parts = [f"step={step}", f"elapsed={time.time() - self.start_time:.0f}s"]
        for name, meter in self.meters.items():
            parts.append(f"{name}={meter.avg:.4f}")
        self.logger.info(" | ".join(parts))

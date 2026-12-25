"""Seeding, logging and small helpers."""

from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch

DTYPE = torch.float32

_LOGGER_NAME = "gatedphys"


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch, and make torch deterministic on CPU."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def get_logger(name: str | None = None) -> logging.Logger:
    """The package logger, or a child of it. The level comes from
    `GATEDPHYS_LOG` (default WARNING)."""
    root = logging.getLogger(_LOGGER_NAME)
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s", "%H:%M:%S"))
        root.addHandler(handler)
        root.setLevel(os.environ.get("GATEDPHYS_LOG", "WARNING").upper())
    return root if name is None else root.getChild(name)


def as_tensor(a: np.ndarray | torch.Tensor) -> torch.Tensor:
    """A float32 tensor view of `a`."""
    if isinstance(a, torch.Tensor):
        return a.to(DTYPE)
    return torch.as_tensor(np.asarray(a, dtype=np.float32))

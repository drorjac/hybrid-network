"""Inner splits of the training and validation units (DESIGN_V2 Section 2).

Training units are dealt into unit folds for support selection and
out-of-fold stacking. Validation units are split by unit into a stopping
half (early stopping) and a calibration half (only the shrinkage alpha).
The two halves are disjoint. With one validation unit it is used for
stopping, the calibration set is empty and the model falls back to
alpha = 1 (protocol amendment 1, A5). Test and OOD rows never enter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import TaskData
from .symbolic import make_folds
from .utils import get_logger

log = get_logger("inner")


@dataclass
class InnerSplits:
    """Row indices into the task's arrays.

    folds: unit folds of the training rows.
    stop: validation rows of the stopping half.
    cal: validation rows of the calibration half; empty when `fallback`.
    fallback: fewer than two validation units, so no calibration.
    """

    folds: list[np.ndarray]
    stop: np.ndarray
    cal: np.ndarray
    fallback: bool = False

    @classmethod
    def make(cls, data: TaskData, n_folds: int, seed: int = 0) -> InnerSplits:
        """Folds from default_rng(20_000 + seed), the validation split from
        default_rng(30_000 + seed); `seed` is the model seed, so matched
        variants share their inner splits."""
        units = data.meta["unit"].to_numpy()
        folds = make_folds(data.splits["train"], units, n_folds, seed)
        val = data.splits["val"]
        vu = np.random.default_rng(30_000 + seed).permutation(np.unique(units[val]))
        if len(vu) < 2:
            log.info("one validation unit: no calibration half, alpha = 1")
            return cls(folds, val, val[:0], fallback=True)
        n_stop = int(np.ceil(len(vu) / 2))
        n_stop = min(max(n_stop, 1), len(vu) - 1)
        stop = val[np.isin(units[val], vu[:n_stop])]
        cal = val[np.isin(units[val], vu[n_stop:])]
        return cls(folds, stop, cal)

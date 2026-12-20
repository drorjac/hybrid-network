"""The arrays a task hands to the models, with its fixed splits."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test", "ood")


@dataclass
class TaskData:
    """Inputs, targets and splits of one task.

    x: (n, d_in) raw inputs, the units the physics prior expects.
    y: (n, d_out) raw targets.
    splits: index arrays for "train", "val", "test" (in distribution) and
        "ood" (out of distribution). Fixed by the task, the same for every
        model and seed.
    meta: one row per sample. "regime" says whether the prior is expected
        to hold; "unit" groups samples that must stay together when the
        training set is subsampled (a trajectory, a day, a cell); "time" and
        "series", when present, are used for gate-over-time figures.
    """

    x: np.ndarray
    y: np.ndarray
    splits: dict[str, np.ndarray]
    meta: pd.DataFrame
    x_names: list[str] = field(default_factory=list)
    y_names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, np.float32)
        y = np.asarray(self.y, np.float32)
        self.y = y[:, None] if y.ndim == 1 else y
        if len(self.x) != len(self.y) or len(self.meta) != len(self.x):
            raise ValueError("x, y and meta must have the same number of rows")
        for name in ("train", "val", "test"):
            if name not in self.splits or len(self.splits[name]) == 0:
                raise ValueError(f"split {name!r} is missing or empty")
        if "regime" not in self.meta:
            self.meta = self.meta.assign(regime="all")
        if "unit" not in self.meta:
            self.meta = self.meta.assign(unit=np.arange(len(self.x)))

    @property
    def y_scale(self) -> np.ndarray:
        """Per-output sd of the target over all samples: the NRMSE scale,
        the same for every split and model of the task."""
        return np.maximum(self.y.std(axis=0), 1e-12)

    def part(self, split: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        idx = self.splits[split]
        return self.x[idx], self.y[idx], self.meta.iloc[idx].reset_index(drop=True)

    def with_train_fraction(self, frac: float, seed: int = 0) -> TaskData:
        """A copy whose training split keeps a fraction of its units (whole
        trajectories, days or cells), drawn with `seed`. Other splits are
        unchanged."""
        if frac >= 1.0:
            return self
        train = self.splits["train"]
        units = self.meta["unit"].to_numpy()[train]
        uniq = np.unique(units)
        rng = np.random.default_rng(10_000 + seed)
        n_keep = max(1, round(frac * len(uniq)))
        keep = rng.choice(uniq, n_keep, replace=False)
        splits = dict(self.splits)
        splits["train"] = train[np.isin(units, keep)]
        return replace(self, splits=splits)


def split_by_unit(
    units: np.ndarray,
    frac: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int | np.random.SeedSequence | np.random.Generator = 0,
) -> dict[str, np.ndarray]:
    """Train, val and test index arrays, whole units to one split. `seed`
    is anything `np.random.default_rng` accepts."""
    uniq = np.unique(units)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_tr = round(frac[0] * len(perm))
    n_va = round(frac[1] * len(perm))
    lab = dict.fromkeys(perm[:n_tr], 0)
    lab.update(dict.fromkeys(perm[n_tr : n_tr + n_va], 1))
    lab.update(dict.fromkeys(perm[n_tr + n_va :], 2))
    code = np.array([lab[u] for u in units])
    return {name: np.flatnonzero(code == i) for i, name in enumerate(("train", "val", "test"))}

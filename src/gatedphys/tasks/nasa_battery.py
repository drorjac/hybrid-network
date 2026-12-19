"""Capacity of real Li-ion cells, ten cycles ahead (NASA PCoE).

Four 18650 cells (B0005, B0006, B0007, B0018) cycled at 24 C until their
capacity fell by about 30 %. The capacity of each discharge is the target.
The test schedule had rest periods of hours to days, after which the
capacity recovers for a few cycles (capacity regeneration).

Input: cycle index k, capacity Q_k, the change over the last five cycles,
and the longest rest (hours) in the coming ten cycles, which is part of
the known test schedule. Target: Q_{k+10}.

Prior: exponential fade over the horizon, Q_{k+10} = Q_k exp(-10 lambda),
lambda learnable. It has no notion of rest, so it holds when the horizon
has no rest over 12 h and fails when it has one. ID splits are blocks of
ten cycles of B0005-B0007; the OOD split is cell B0018, which ran a
different schedule.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import torch

from ..data import TaskData, split_by_unit
from ..datasets import NASA_CELLS, cache_dir, data_root
from ..physics import CallablePhysics, PhysicalParameter, Physics
from .base import Predictor, Task, register

H = 10


def read_cell(path) -> tuple[np.ndarray, np.ndarray]:
    """Capacities (Ah) and hours since the previous discharge, per discharge."""
    from scipy.io import loadmat

    name = path.stem
    cyc = loadmat(path, simplify_cells=True)[name]["cycle"]
    dis = [c for c in cyc if c["type"] == "discharge"]
    t = [dt.datetime(*[int(v) for v in c["time"][:5]]) for c in dis]  # type: ignore[arg-type,misc]
    q = np.array([float(c["data"]["Capacity"]) for c in dis])
    gap = np.r_[0.0, [(t[i] - t[i - 1]).total_seconds() / 3600 for i in range(1, len(t))]]
    return q, gap


def _prior(x: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    return x[:, 1] * torch.exp(-H * p["lam"])


@register
class NasaBattery(Task):
    name = "nasa_battery"
    kind = "real"
    summary = "NASA PCoE Li-ion cells: capacity ten cycles ahead, with capacity regeneration after rests."
    prior = "Exponential capacity fade, rate learnable."
    breaks = "Horizons containing a rest of more than 12 h, after which capacity regenerates."
    ood = "Cell B0018, held out (different schedule)."

    def available(self) -> bool:
        return all((data_root() / "nasa_battery" / f"{c}.mat").exists() for c in NASA_CELLS)

    def build(self) -> TaskData:
        cache = cache_dir() / "nasa_battery.npz"
        if cache.exists():
            z = np.load(cache)
            arr = z["arr"]
        else:
            rows = []
            for ci, c in enumerate(NASA_CELLS):
                q, gap = read_cell(data_root() / "nasa_battery" / f"{c}.mat")
                for k in range(5, len(q) - H):
                    rest = gap[k + 1 : k + H + 1].max()
                    rows.append((k, q[k], q[k] - q[k - 5], rest, q[k + H], ci))
            arr = np.array(rows, float)
            np.savez(cache, arr=arr)
        x, y, cell = arr[:, :4], arr[:, 4], arr[:, 5].astype(int)
        unit = cell * 1000 + (x[:, 0] // 10).astype(int)
        meta = pd.DataFrame(
            {
                "unit": unit,
                "series": [NASA_CELLS[c] for c in cell],
                "time": x[:, 0],
                "regime": np.where(x[:, 3] > 12, "prior breaks (rest > 12 h)", "prior holds"),
            }
        )
        is_ood = cell == 3
        idx_id = np.flatnonzero(~is_ood)
        sp = split_by_unit(unit[idx_id], seed=0)
        splits = {k: idx_id[v] for k, v in sp.items()}
        splits["ood"] = np.flatnonzero(is_ood)
        return TaskData(
            x, y, splits, meta, ["cycle", "capacity", "delta5", "max_rest_h"], ["capacity_next10"]
        )

    def physics(self) -> Physics:
        return CallablePhysics(_prior, {"lam": PhysicalParameter(0.002, learnable=True, positive=True)})

    def residual(self, fn: Predictor, x: torch.Tensor, physics: Physics) -> torch.Tensor:
        # without a rest the cell cannot gain capacity
        y = fn(x)[:, 0]
        no_rest = (x[:, 3] <= 12).float()
        return (no_rest * torch.relu(y - x[:, 1]))[:, None]

"""Simulated battery capacity fade with a knee the prior does not have.

Truth, capacity Q (fraction of nominal) at cycle n, for a cell at
temperature T (C) cycled at rate c (C-rate):

    Q(n) = 1 - a_cell s(T) sqrt(n) - b (n - n_k)_+^2,
    s(T) = exp(-Ea / R (1 / T_K - 1 / 298.15)),
    n_k  = 1400 / c^0.7 * (1 - 0.012 (25 - T)_+),

the square-root term for growth of the solid-electrolyte interphase, the
quadratic term for the accelerated fade after lithium plating starts.
Prior: the square-root term only, with a learnable rate a.

Input (n, T, c, Q_n), target Q_{n+50}. The prior holds before the knee and
fails after it. The OOD split holds cells at 10 and 50 C; training cells
run at 15-45 C.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..data import TaskData, split_by_unit
from ..physics import CallablePhysics, PhysicalParameter, Physics
from ..symbolic import Library, polynomial_features
from .base import Predictor, Task, register

EA_R = 3500.0  # activation energy over the gas constant, K
A_SEI = 0.0045
B_KNEE = 6e-7
H = 50  # cycles ahead


def arrhenius(T_c):
    return torch.exp(-EA_R * (1 / (T_c + 273.15) - 1 / 298.15))


def _prior(x: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    n, T, q = x[:, 0], x[:, 1], x[:, 3]
    return q - p["a"] * arrhenius(T) * (torch.sqrt(n + H) - torch.sqrt(n))


def _linear_fade(x: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    return x[:, 3] - p["a_l"] * arrhenius(x[:, 1]) * H


def _power_fade(x: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    n, T, q = x[:, 0], x[:, 1], x[:, 3]
    z = p["z"]
    return q - p["a"] * arrhenius(T) * ((n + H) ** z - n.clamp_min(1e-9) ** z)


@register
class BatterySim(Task):
    name = "battery_sim"
    summary = "Simulated capacity fade, 50 cycles ahead, with an unmodelled knee."
    prior = "Square-root SEI fade with Arrhenius temperature factor, rate learnable."
    breaks = "After the knee (lithium plating), earlier for cold cells and high C-rates."
    ood = "Cells at 10 C and 50 C (training: 15-45 C)."

    def build(self) -> TaskData:
        rng = self.rng()
        rows = []
        cell = 0
        for T in (10, 15, 20, 25, 30, 35, 40, 45, 50):
            for c in (0.5, 1.0, 2.0):
                for _ in range(4):
                    a = A_SEI * np.exp(rng.normal(0, 0.1))
                    nk = 1400 / c**0.7 * (1 - 0.012 * max(25 - T, 0)) * np.exp(rng.normal(0, 0.05))
                    n = np.arange(0, 2001, 10, dtype=float)
                    s = float(np.exp(-EA_R * (1 / (T + 273.15) - 1 / 298.15)))
                    Q = 1 - a * s * np.sqrt(n) - B_KNEE * np.clip(n - nk, 0, None) ** 2
                    Q = Q + rng.normal(0, 0.002, Q.shape)
                    alive = Q > 0.6
                    n, Q = n[alive], Q[alive]
                    step = H // 10
                    for i in range(len(n) - step):
                        rows.append((n[i], T, c, Q[i], Q[i + step], cell, n[i] >= nk))
                    cell += 1
        arr = np.array(rows, float)
        x, y = arr[:, :4], arr[:, 4]
        cells, after = arr[:, 5].astype(int), arr[:, 6].astype(bool)
        meta = pd.DataFrame(
            {
                "unit": cells,
                "series": cells,
                "time": x[:, 0],
                "regime": np.where(after, "prior breaks", "prior holds"),
            }
        )
        is_ood = np.isin(x[:, 1], (10, 50))
        idx_id = np.flatnonzero(~is_ood)
        sp = split_by_unit(cells[idx_id], seed=self.split_seed)
        splits = {k: idx_id[v] for k, v in sp.items()}
        splits["ood"] = np.flatnonzero(is_ood)
        return TaskData(x, y, splits, meta, ["cycle", "temp_c", "c_rate", "capacity"], ["capacity_next"])

    def physics(self) -> Physics:
        return CallablePhysics(_prior, {"a": PhysicalParameter(0.003, learnable=True, positive=True)})

    def physics_branches(self) -> dict[str, Physics]:
        return {
            "prior": self.physics(),
            "linear_fade": CallablePhysics(
                _linear_fade, {"a_l": PhysicalParameter(1e-5, learnable=True, positive=True)}
            ),
            "power_fade": CallablePhysics(
                _power_fade,
                {
                    "a": PhysicalParameter(0.003, learnable=True, positive=True),
                    "z": PhysicalParameter(0.5, learnable=True, bounds=(0.3, 1.0)),
                },
            ),
        }

    def library(self) -> Library:
        """Degree-2 polynomial in (n/1000, c, (T-25)/10, 1-Q)."""
        tr = [lambda v: v / 1000, lambda v: v, lambda v: (v - 25) / 10, lambda v: 1 - v]
        feats = polynomial_features([0, 2, 1, 3], ["n", "c", "T", "1-Q"], 2, source="x", transforms=tr)
        return Library(feats, "output", [0], ["capacity_next"])

    def residual(self, fn: Predictor, x: torch.Tensor, physics: Physics) -> torch.Tensor:
        # capacity does not recover: penalise any predicted increase,
        # and pull towards the SEI law (a soft consistency term)
        y = fn(x)
        rise = torch.relu(y[:, 0] - x[:, 3])
        return torch.cat([rise, 0.3 * (y - physics(x))[:, 0]])[:, None]

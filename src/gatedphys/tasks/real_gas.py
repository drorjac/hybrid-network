"""Pressure of a dense gas (CO2) from its temperature and density.

Truth (van der Waals, CO2 constants):
    p = rho R T / (1 - b rho) - a rho^2,  a = 0.3640 Pa m^6 mol^-2,
    b = 4.267e-5 m^3 mol^-1, R = 8.314462618 J mol^-1 K^-1, p in MPa.
Prior: the ideal gas, p = rho R T, with no learnable parameter.

80 isotherms with T ~ U(320, 450) K, above the vdW critical temperature
(304 K), so every isotherm is monotone; 40 densities per isotherm,
rho ~ U(50, 4000) mol/m^3. Noise: p (1 + 0.003 e1) + 0.005 e2 MPa.

Splits (protocol amendment 1, A6). 20 isotherms, drawn with the split
stream, are OOD isotherms; their rows with rho > 2500 form the OOD split.
The other 60 isotherms give the train/val/test rows with rho <= 2500,
split 70/15/15 by isotherm. The remaining rows (OOD isotherms at low
density, development isotherms at high density) are dropped. OOD
isotherms come from the same temperature range, so the shift is in
density only: the estimand is density extrapolation on unseen isotherms.

Input (T, rho), target p. The prior holds where it is within 2 % of the
truth. In units of tau = T/300 and r = rho/1000 (kmol/m^3), the expansion
of the discrepancy starts with -0.3640 r^2 + 0.10643 tau r^2 +
0.004541 tau r^3; the remainder after these terms is below 0.013 MPa for
rho <= 2500 and grows above it.
"""

from __future__ import annotations

import functools
from typing import ClassVar

import numpy as np
import pandas as pd
import torch

from ..data import TaskData, split_by_unit
from ..physics import CallablePhysics, PhysicalParameter, Physics
from ..symbolic import Feature, Library
from .base import Predictor, Task, register

R_GAS = 8.314462618
A_VDW, B_VDW = 0.3640, 4.267e-5
RHO_SPLIT = 2500.0


def vdw_pressure(T: np.ndarray, rho: np.ndarray, a: float = A_VDW, b: float = B_VDW) -> np.ndarray:
    """van der Waals pressure in MPa."""
    return (rho * R_GAS * T / (1 - b * rho) - a * rho**2) / 1e6


def _ideal(x: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    return x[:, 1] * R_GAS * x[:, 0] / 1e6


def _virial2(x: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    return _ideal(x, p) + p["B"] * (x[:, 1] / 1000) ** 2


def _vdw(x: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    T, rho = x[:, 0], x[:, 1]
    return (rho * R_GAS * T / (1 - p["b"] * rho) - p["a"] * rho**2) / 1e6


def _gas_term(z: torch.Tensor, x: torch.Tensor, t: float, p: dict, i: int, j: int) -> torch.Tensor:
    return (x[:, 0] / 300) ** i * (x[:, 1] / 1000) ** j


@register
class RealGas(Task):
    name = "real_gas"
    summary = "Pressure of CO2 at high density: van der Waals truth, ideal-gas prior."
    prior = "Ideal gas, p = rho R T."
    breaks = "High density, where attraction and excluded volume matter."
    ood = "Densities 2500-4000 mol/m^3 on 20 unseen isotherms (training: 50-2500 on the other isotherms)."
    library_status = "oracle"
    true_terms: ClassVar[dict[str, dict[str, float]]] = {
        "p": {"r^2": -0.3640, "tau r^2": 0.10643, "tau r^3": 0.004541}
    }
    #: the true terms are the leading terms of an infinite expansion
    truth_is_truncation: ClassVar[bool] = True

    n_iso, n_rho, n_ood_iso = 80, 40, 20

    def build(self) -> TaskData:
        rng = self.rng()
        T_iso = rng.uniform(320.0, 450.0, self.n_iso)
        rho = rng.uniform(50.0, 4000.0, (self.n_iso, self.n_rho))
        T = np.broadcast_to(T_iso[:, None], rho.shape)
        p = vdw_pressure(T, rho)
        e1, e2 = rng.normal(size=p.shape), rng.normal(size=p.shape)
        p_obs = p * (1 + 0.003 * e1) + 0.005 * e2
        iso = np.broadcast_to(np.arange(self.n_iso)[:, None], rho.shape)
        srng = np.random.default_rng(self.split_seed)
        ood_iso = srng.choice(self.n_iso, self.n_ood_iso, replace=False)
        is_ood_iso = np.isin(iso, ood_iso)
        high = rho > RHO_SPLIT
        keep = (is_ood_iso & high) | (~is_ood_iso & ~high)
        x = np.stack([T[keep], rho[keep]], axis=1)
        y = p_obs[keep]
        unit = iso[keep]
        ideal = x[:, 1] * R_GAS * x[:, 0] / 1e6
        rel = np.abs(p[keep] - ideal) / np.abs(p[keep])
        meta = pd.DataFrame(
            {
                "unit": unit,
                "series": unit,
                "time": x[:, 1],
                "regime": np.where(rel < 0.02, "prior holds", "prior breaks"),
            }
        )
        ood = is_ood_iso[keep]
        idx_id = np.flatnonzero(~ood)
        sp = split_by_unit(unit[idx_id], seed=srng)
        splits = {k: idx_id[v] for k, v in sp.items()}
        splits["ood"] = np.flatnonzero(ood)
        return TaskData(x, y, splits, meta, ["T", "rho"], ["p"])

    def physics(self) -> Physics:
        return CallablePhysics(_ideal)

    def physics_branches(self) -> dict[str, Physics]:
        return {
            "prior": self.physics(),
            "virial2": CallablePhysics(_virial2, {"B": PhysicalParameter(0.0, learnable=True)}),
            "vdw": CallablePhysics(
                _vdw,
                {
                    "a": PhysicalParameter(0.2, learnable=True, positive=True),
                    "b": PhysicalParameter(3e-5, learnable=True, positive=True),
                },
            ),
        }

    def library(self) -> Library:
        """Powers of r = rho/1000 times 1, tau and tau^2, tau = T/300."""
        spec = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 1), (1, 2), (1, 3), (1, 4), (2, 1), (2, 2)]

        def name(i: int, j: int) -> str:
            t = {0: "", 1: "tau ", 2: "tau^2 "}[i]
            return f"{t}r" if j == 1 else f"{t}r^{j}"

        feats = [Feature(name(i, j), functools.partial(_gas_term, i=i, j=j)) for i, j in spec]
        return Library(feats, "output", [0], ["p"])

    def true_map(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        return vdw_pressure(x[:, 0], x[:, 1])[:, None]

    def residual(self, fn: Predictor, x: torch.Tensor, physics: Physics) -> torch.Tensor:
        # at low density the gas is ideal
        return fn(x) - physics(x)

    def collocation(self, data: TaskData, n: int, rng: np.random.Generator) -> np.ndarray:
        T = rng.uniform(320.0, 450.0, n)
        rho = rng.uniform(50.0, 200.0, n)
        return np.stack([T, rho], axis=1).astype(np.float32)

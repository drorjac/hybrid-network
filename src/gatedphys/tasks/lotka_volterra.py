"""Predator and prey with a carrying capacity and seasons the prior lacks.

Truth:  u' = a u (1 - u / K)(1 + eps sin(2 pi t / P)) - b u v
        v' = d u v - c v
Prior:  u' = a u - b u v,  v' = d u v - c v   (classic Lotka-Volterra)

Input: prey u, predator v, and the season as cos and sin of 2 pi t / P.
Target: (u, v) dt = 0.5 later. The logistic factor matters when the prey
is abundant, so the prior holds at low prey density (u < 3) and fails above
it. The OOD split holds trajectories started from larger populations.
"""

from __future__ import annotations

import functools
from typing import ClassVar

import numpy as np
import pandas as pd
import torch

from ..data import TaskData, split_by_unit
from ..physics import ODEPhysics, PhysicalParameter, Physics
from ..symbolic import Feature, Library
from ._ode import OneStepODETask, rk4_path
from .base import register

A, B, C, D, K, EPS, P = 1.0, 0.5, 0.6, 0.2, 30.0, 0.2, 12.0
DT = 0.5


def _prior_rhs(s, x, tau, p):
    u, v = s[:, 0], s[:, 1]
    return torch.stack([p["a"] * u - p["b"] * u * v, p["d"] * u * v - p["c"] * v], dim=1)


def _logistic_rhs(s, x, tau, p):
    u, v = s[:, 0], s[:, 1]
    return torch.stack([p["a"] * u * (1 - u / p["K"]) - p["b"] * u * v, p["d"] * u * v - p["c"] * v], dim=1)


def _holling_rhs(s, x, tau, p):
    u, v = s[:, 0], s[:, 1]
    sat = 1 + p["h"] * u
    return torch.stack([p["a"] * u - p["b"] * u * v / sat, p["d"] * u * v / sat - p["c"] * v], dim=1)


def _season(x, tau):
    """cos and sin of the season phase, advanced by tau within the step."""
    c, sn = x[:, 2], x[:, 3]
    d = 2 * np.pi * tau / P
    return c * np.cos(d) - sn * np.sin(d), sn * np.cos(d) + c * np.sin(d)


def _lv_term(s, x, t, p, g, k: int):
    """Monomial g(s), times the season's cos (k = 0) or sin (k = 1)."""
    return g(s) if k < 0 else g(s) * _season(x, t)[k]


def lv_library() -> Library:
    """u, v, u^2, u v, v^2 times 1, cos and sin of the advancing season phase,
    in both equations."""
    monos = {
        "u": lambda s: s[:, 0],
        "v": lambda s: s[:, 1],
        "u^2": lambda s: s[:, 0] ** 2,
        "u v": lambda s: s[:, 0] * s[:, 1],
        "v^2": lambda s: s[:, 1] ** 2,
    }
    feats = [Feature(n, functools.partial(_lv_term, g=g, k=-1)) for n, g in monos.items()]
    for k, tag in ((0, "cos"), (1, "sin")):
        feats += [Feature(f"{n} {tag}", functools.partial(_lv_term, g=g, k=k)) for n, g in monos.items()]
    return Library(feats, "rhs", [0, 1], ["prey", "predator"])


@register
class LotkaVolterra(OneStepODETask):
    name = "lotka_volterra"
    summary = "Predator-prey one step of 0.5, with unmodelled carrying capacity and seasonal growth."
    prior = "Classic Lotka-Volterra with the true rates."
    breaks = "Abundant prey (u > 3), where the logistic limit acts."
    ood = "Trajectories started from prey 6-10 (training: 0.5-6)."
    library_status = "oracle"
    true_terms: ClassVar[dict[str, dict[str, float]]] = {
        "prey": {"u sin": A * EPS, "u^2": -A / K, "u^2 sin": -A * EPS / K}
    }

    n_traj, t_end, noise = 200, 40.0, 0.01

    def build(self) -> TaskData:
        rng = self.rng()
        m = self.n_traj
        u0 = rng.uniform(0.5, 10.0, m)
        y0 = np.stack([u0, rng.uniform(0.5, 4.0, m)], axis=1)
        t_off = rng.uniform(0, P, m)

        def f(y, t):
            u, v = y[:, 0], y[:, 1]
            season = 1 + EPS * np.sin(2 * np.pi * (t + t_off) / P)
            return np.stack([A * u * (1 - u / K) * season - B * u * v, D * u * v - C * v], axis=1)

        every = 50
        ts, ys = rk4_path(f, y0, self.t_end, DT / every, every)
        ys = np.clip(ys * (1 + rng.normal(0, self.noise, ys.shape)), 1e-4, None)
        T = len(ts)
        tt = ts[:-1, None] + t_off[None, :]
        x = np.stack(
            [ys[:-1, :, 0], ys[:-1, :, 1], np.cos(2 * np.pi * tt / P), np.sin(2 * np.pi * tt / P)], axis=-1
        ).reshape(-1, 4)
        y = ys[1:].reshape(-1, 2)
        traj = np.broadcast_to(np.arange(m)[None, :], (T - 1, m)).reshape(-1)
        meta = pd.DataFrame(
            {
                "unit": traj,
                "series": traj,
                "time": np.broadcast_to(ts[:-1, None], (T - 1, m)).reshape(-1),
                "regime": np.where(x[:, 0] < 3.0, "prior holds", "prior breaks"),
            }
        )
        is_ood = u0[traj] > 6.0
        idx_id = np.flatnonzero(~is_ood)
        sp = split_by_unit(traj[idx_id], seed=self.split_seed)
        splits = {k: idx_id[v] for k, v in sp.items()}
        splits["ood"] = np.flatnonzero(is_ood)
        return TaskData(
            x,
            y,
            splits,
            meta,
            ["prey", "predator", "cos_season", "sin_season"],
            ["prey_next", "predator_next"],
        )

    @staticmethod
    def _params() -> dict[str, PhysicalParameter]:
        return {k: PhysicalParameter(v) for k, v in {"a": A, "b": B, "c": C, "d": D}.items()}

    def physics(self) -> ODEPhysics:
        return ODEPhysics(_prior_rhs, [0, 1], DT, self._params(), substeps=10)

    def physics_branches(self) -> dict[str, Physics]:
        logi = {**self._params(), "K": PhysicalParameter(20.0, learnable=True, positive=True)}
        holl = {**self._params(), "h": PhysicalParameter(0.05, learnable=True, positive=True)}
        return {
            "prior": self.physics(),
            "logistic": ODEPhysics(_logistic_rhs, [0, 1], DT, logi, substeps=10),
            "holling": ODEPhysics(_holling_rhs, [0, 1], DT, holl, substeps=10),
        }

    def library(self) -> Library:
        return lv_library()

    def true_map(self, x: np.ndarray) -> np.ndarray:
        """RK4 of the true field from each input state over dt, 40 substeps,
        with the season advancing from the input phase."""
        x = np.asarray(x, float)
        s = x[:, :2].copy()
        h = DT / 40

        def f(y, tau):
            u, v = y[:, 0], y[:, 1]
            season = 1 + EPS * _season(x, tau)[1]
            return np.stack([A * u * (1 - u / K) * season - B * u * v, D * u * v - C * v], axis=1)

        for i in range(40):
            t = i * h
            k1 = f(s, t)
            k2 = f(s + 0.5 * h * k1, t + 0.5 * h)
            k3 = f(s + 0.5 * h * k2, t + 0.5 * h)
            k4 = f(s + h * k3, t + h)
            s = s + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        return s

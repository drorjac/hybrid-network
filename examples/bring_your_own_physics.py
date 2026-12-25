"""Add a task in under 30 lines: Newton cooling read by a sensor that saturates.

Run: python examples/bring_your_own_physics.py
"""

import numpy as np
import pandas as pd
import torch

import gatedphys as gp
from gatedphys.data import split_by_unit


@gp.tasks.register
class Cooling(gp.tasks.Task):
    name = "cooling"

    def build(self):
        rng = np.random.default_rng(0)
        x = np.c_[rng.uniform(30, 300, 5000), rng.uniform(0, 10, 5000)]  # start temperature (C), time (min)
        T = 20 + (x[:, 0] - 20) * np.exp(-0.3 * x[:, 1])  # Newton's law of cooling
        y = np.minimum(T, 150 + 0.2 * (T - 150)) + rng.normal(0, 1, len(T))  # the sensor saturates
        meta = pd.DataFrame(
            {"unit": np.arange(5000) // 50, "regime": np.where(T < 150, "prior holds", "prior breaks")}
        )
        hot = x[:, 0] > 250  # out of distribution: the hottest starts
        idx = np.flatnonzero(~hot)
        splits = {k: idx[v] for k, v in split_by_unit(meta.unit.to_numpy()[idx]).items()} | {
            "ood": np.flatnonzero(hot)
        }
        return gp.TaskData(x, y, splits, meta, ["T0", "t"], ["T"])

    def physics(self):
        newton = lambda x, p: 20 + (x[:, 0] - 20) * torch.exp(-p["k"] * x[:, 1])  # noqa: E731
        return gp.CallablePhysics(newton, {"k": gp.PhysicalParameter(0.1, learnable=True, positive=True)})


print(gp.compare("cooling", seeds=(0, 1, 2)).to_string())

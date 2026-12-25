import numpy as np
import pandas as pd
import pytest
import torch

import gatedphys as gp
from gatedphys.data import split_by_unit
from gatedphys.tasks.base import Task


class LineTask(Task):
    """y = 2 x outside a kink, prior y = s x with s learnable (true 2)."""

    name = "test_line"

    def build(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(-1, 1, (1200, 1)).astype(np.float32)
        y = 2 * x[:, 0] + np.where(x[:, 0] > 0.5, 1.5 * (x[:, 0] - 0.5), 0.0)
        y = y + rng.normal(0, 0.01, len(y))
        unit = np.arange(len(x)) // 10
        meta = pd.DataFrame(
            {
                "unit": unit,
                "regime": np.where(x[:, 0] > 0.5, "prior breaks", "prior holds"),
                "time": x[:, 0],
                "series": 0,
            }
        )
        sp = split_by_unit(unit[x[:, 0] < 0.8], seed=0)
        id_idx = np.flatnonzero(x[:, 0] < 0.8)
        splits = {k: id_idx[v] for k, v in sp.items()}
        splits["ood"] = np.flatnonzero(x[:, 0] >= 0.8)
        return gp.TaskData(x, y, splits, meta, ["x"], ["y"])

    def physics(self):
        return gp.CallablePhysics(lambda x, p: p["s"] * x, {"s": gp.PhysicalParameter(1.0, learnable=True)})

    def residual(self, fn, x, physics):
        return fn(x) - physics(x)


@pytest.fixture
def line_task():
    return LineTask()


@pytest.fixture(autouse=True)
def _threads():
    torch.set_num_threads(1)

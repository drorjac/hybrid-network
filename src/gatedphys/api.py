"""One-call comparison of model families on a task."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from . import tasks
from .metrics import mean_ci
from .models import FAMILIES, ModelConfig
from .tasks.base import Task
from .training import TrainConfig, build_model, fit


def compare(
    task: str | Task,
    families: Sequence[str] = FAMILIES,
    seeds: Sequence[int] = (0, 1, 2),
    model_config: ModelConfig | None = None,
    **train_kwargs,
) -> pd.DataFrame:
    """Fit every family with every seed on `task`; return mean NRMSE and the
    95 % interval half-width on the test and OOD splits, the mean gate, and
    the fitted physical parameters of seed 0."""
    t = tasks.get(task) if isinstance(task, str) else task
    rows = []
    for fam in families:
        res = [
            fit(build_model(fam, t, model_config, seed=s), t, TrainConfig(seed=s, **train_kwargs))
            for s in seeds
        ]
        row: dict[str, object] = {"family": fam}
        for split in ("test", "ood"):
            m, h = mean_ci([r.metrics[split]["nrmse"] for r in res])
            row[f"{split}_nrmse"] = round(m, 4)
            row[f"{split}_ci"] = round(h, 4) if h == h else None
        gates = [g for r in res if (g := r.metrics["test"].get("gate_mean")) is not None]
        row["gate"] = round(sum(gates) / len(gates), 3) if gates else None
        row["params"] = {k: round(v, 4) for k, v in res[0].physical_parameters.items()}
        rows.append(row)
    return pd.DataFrame(rows).set_index("family")

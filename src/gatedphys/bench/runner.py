"""Run the benchmark: every task x variant x seed x training fraction.

Results go to `<out>/runs.csv` (one row per fit and split), `<out>/regimes.csv`
(error and gate by regime) and `<out>/preds/` (predictions of seed 0 at the
full training set, for figures). A job already in runs.csv is skipped, so
an interrupted run resumes where it stopped.

Variants:

    physics, nn, residual, gated        the four families, default settings
    pinn@w                               PINN with physics weight w
    gated:x, gated:preds                 gate that sees only inputs / only branch outputs
    gated:fixed                          no gate: a fixed 0.5 blend
    gated:noaux                          no auxiliary branch losses
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..metrics import regression_metrics
from ..models import ModelConfig
from ..training import TrainConfig, build_model, fit

CORE = ("physics", "nn", "residual", "gated")
PINN_WEIGHTS = (0.01, 0.1, 1.0, 10.0)
GATE_ABLATIONS = ("gated:x", "gated:preds", "gated:fixed", "gated:noaux")
FRACTIONS = (0.05, 0.1, 0.25, 0.5)

RUN_COLS = [
    "task", "variant", "family", "seed", "frac", "split", "nrmse", "rmse", "mae", "nbias", "r2", "n",
    "gate_mean", "epochs", "seconds", "n_train", "params", "key",
]  # fmt: skip
REGIME_COLS = ["task", "variant", "seed", "frac", "split", "regime", "nrmse", "nbias", "n", "gate_mean"]


def variant_spec(variant: str) -> tuple[str, ModelConfig]:
    """Family and model config of a variant name."""
    if variant.startswith("pinn@"):
        return "pinn", ModelConfig(pinn_weight=float(variant.split("@")[1]))
    if variant.startswith("gated:"):
        opt = variant.split(":")[1]
        if opt == "noaux":
            return "gated", ModelConfig(aux_weight=0.0)
        return "gated", ModelConfig(gate_inputs=opt)
    return variant, ModelConfig()


@dataclass(frozen=True)
class Job:
    task: str
    variant: str
    seed: int
    frac: float = 1.0

    @property
    def key(self) -> str:
        return f"{self.task}|{self.variant}|{self.seed}|{self.frac:g}"


_TASKS: dict = {}


def _task(name: str):
    from .. import tasks

    if name not in _TASKS:
        _TASKS[name] = tasks.get(name)
    return _TASKS[name]


def run_job(job: Job, pred_dir: str | None = None, device: str = "cpu") -> tuple[list[dict], list[dict]]:
    """Fit one job; return its rows for runs.csv and regimes.csv."""
    import torch

    torch.set_num_threads(1)
    task = _task(job.task)
    data = task.load()
    family, mcfg = variant_spec(job.variant)
    model = build_model(family, task, mcfg, seed=job.seed)
    res = fit(model, task, TrainConfig(seed=job.seed, train_fraction=job.frac, device=device))
    base = {
        "task": job.task,
        "variant": job.variant,
        "family": family,
        "seed": job.seed,
        "frac": job.frac,
        "epochs": res.epochs,
        "seconds": round(res.seconds, 2),
        "n_train": len(data.with_train_fraction(job.frac, job.seed).splits["train"]),
        "params": json.dumps(res.physical_parameters),
        "key": job.key,
    }
    runs = [{**base, "split": s, **m} for s, m in res.metrics.items()]
    regimes = []
    for split in ("test", "ood"):
        if split not in res.predictions:
            continue
        _, y, meta = data.part(split)
        p = res.predictions[split]
        for reg, idx in meta.groupby("regime").indices.items():
            m = regression_metrics(p["y"][idx], y[idx], data.y_scale)
            row = {
                "task": job.task,
                "variant": job.variant,
                "seed": job.seed,
                "frac": job.frac,
                "split": split,
            }
            row.update(regime=reg, nrmse=m["nrmse"], nbias=m["nbias"], n=m["n"])
            row["gate_mean"] = float(p["gate"][idx].mean()) if "gate" in p else np.nan
            regimes.append(row)
    if pred_dir and job.seed == 0 and job.frac == 1.0:
        out = {}
        for split in ("test", "ood"):
            for k, v in res.predictions.get(split, {}).items():
                out[f"{split}_{k}"] = v
            out[f"{split}_idx"] = data.splits[split]
        np.savez_compressed(Path(pred_dir) / f"{job.task}__{job.variant}.npz", **out)  # type: ignore[arg-type]
    return runs, regimes


def _worker(job: Job, pred_dir: str, device: str = "cpu") -> tuple[str, list[dict], list[dict], str | None]:
    try:
        runs, regimes = run_job(job, pred_dir, device)
        return job.key, runs, regimes, None
    except Exception as e:  # report and go on with the other jobs
        return job.key, [], [], f"{type(e).__name__}: {e}"


def jobs_for(
    suite: str, task_names: Sequence[str], seeds: Sequence[int], out: Path | None = None
) -> list[Job]:
    """The jobs of a suite: "main", "pinn", "gate", "curves"."""
    jobs: list[Job] = []
    for t in task_names:
        if suite == "main":
            jobs += [Job(t, v, s) for v in CORE for s in seeds]
        elif suite == "pinn":
            jobs += [Job(t, f"pinn@{w:g}", s) for w in PINN_WEIGHTS for s in seeds]
        elif suite == "gate":
            jobs += [Job(t, v, s) for v in GATE_ABLATIONS for s in seeds]
        elif suite == "curves":
            pinn = best_pinn_variant(out, t) if out else "pinn@0.1"
            jobs += [Job(t, v, s, f) for v in (*CORE, pinn) for s in seeds for f in FRACTIONS]
        else:
            raise ValueError(f"unknown suite {suite!r}")
    return jobs


def best_pinn_variant(out: Path, task: str) -> str:
    """The PINN weight with the lowest mean validation NRMSE on `task`."""
    p = out / "runs.csv"
    if not p.exists():
        return "pinn@0.1"
    df = pd.read_csv(p)
    df = df[(df.task == task) & df.variant.str.startswith("pinn@") & (df.split == "val") & (df.frac == 1.0)]
    if df.empty:
        return "pinn@0.1"
    return str(df.groupby("variant")["nrmse"].mean().idxmin())


def run(jobs: Iterable[Job], out: Path, workers: int | None = None, log=print, device: str = "cpu") -> None:
    """Run the jobs not yet in `out/runs.csv`, in parallel processes. With a
    GPU `device` every worker shares that GPU, so use few workers."""
    out.mkdir(parents=True, exist_ok=True)
    pred_dir = out / "preds"
    pred_dir.mkdir(exist_ok=True)
    runs_p, reg_p, err_p = out / "runs.csv", out / "regimes.csv", out / "errors.csv"
    done = set(pd.read_csv(runs_p)["key"]) if runs_p.exists() else set()
    todo = [j for j in jobs if j.key not in done]
    if not todo:
        log("nothing to do")
        return
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    log(f"{len(todo)} jobs on {workers} workers")
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(_worker, j, str(pred_dir), device): j for j in todo}
        for i, f in enumerate(as_completed(futs), 1):
            key, runs, regimes, err = f.result()
            if err:
                pd.DataFrame([{"key": key, "error": err}]).to_csv(
                    err_p, mode="a", header=not err_p.exists(), index=False
                )
                log(f"[{i}/{len(todo)}] {key} FAILED {err}")
                continue
            pd.DataFrame(runs).reindex(columns=RUN_COLS).to_csv(
                runs_p, mode="a", header=not runs_p.exists(), index=False
            )
            if regimes:
                pd.DataFrame(regimes).reindex(columns=REGIME_COLS).to_csv(
                    reg_p, mode="a", header=not reg_p.exists(), index=False
                )
            if i % 20 == 0 or i == len(todo):
                log(f"[{i}/{len(todo)}] {time.time() - t0:.0f}s")

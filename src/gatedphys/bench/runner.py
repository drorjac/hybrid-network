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
    symres, symres:<opt>                 symbolic residual hybrid and its ablations
    mixture, mixture:<opt>               support-aware mixture and its ablations

The V2 suites (DESIGN_V2 8.3) add `data_seed` to a job: a non-zero seed
regenerates the task's data, and every variant on that dataset uses the
task's derived model seed. A fit that raises or predicts non-finite values
is rerun once with the model seed plus 100; if it fails again it is
recorded as a row with `failed = 1` and the error (protocol amendment 1, A1).
"""

from __future__ import annotations

import json
import math
import os
import resource
import sys
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..metrics import regression_metrics
from ..models import ModelConfig
from ..training import FitResult, TrainConfig, build_model, fit

CORE = ("physics", "nn", "residual", "gated")
PINN_WEIGHTS = (0.01, 0.1, 1.0, 10.0)
GATE_ABLATIONS = ("gated:x", "gated:preds", "gated:fixed", "gated:noaux")
FRACTIONS = (0.05, 0.1, 0.25, 0.5)

SYMRES_OPTS: dict[str, dict] = {
    "": {},
    "nonet": {"use_net": False},
    "nolib": {"lib": "none"},
    "minus": {"lib": "minus"},
    "libminus": {"lib": "minus"},
    "dense": {"lib": "dense"},
    "noortho": {"ortho_weight": 0.0},
    "nosupport": {"support": False},
    "noshrink": {"shrink": False},
    "joint": {"staged": False},
    "joint-noortho": {"staged": False, "ortho_weight": 0.0},
}
MIXTURE_OPTS: dict[str, dict] = {
    "": {},
    "stack": {"use_net": False, "mix_gate": "global"},
    "convex": {"mix_convex": True},
    "local": {"mix_gate": "local"},
    "nosym": {"mix_symbolic": False},
}

NEW_TASKS = ("pendulum_drag", "pendulum_drag_inverse", "pendulum_magnet", "real_gas")
SIMULATED = (
    "battery_sim", "heat", "heat_inverse", "heat_exact", "lotka_volterra", "oscillator_inverse",
    "pendulum", "rain_sensor", *NEW_TASKS,
)  # fmt: skip
ORACLE = ("oscillator_inverse", "lotka_volterra", "pendulum_drag", "pendulum_drag_inverse", "real_gas")
DEV_MAIN = ("symres", "symres:nonet", "symres:nolib", "mixture", "mixture:stack", "mixture:convex")
ABL6 = (
    "pendulum_drag_inverse",
    "oscillator_inverse",
    "heat_exact",
    "real_gas",
    "rain_sensor",
    "nasa_battery",
)
CURVE8 = (
    "pendulum", "pendulum_drag", "oscillator_inverse", "heat", "heat_exact", "real_gas", "battery_sim",
    "nasa_battery",
)  # fmt: skip
CONFIRM_FIXED = ("physics", "nn", "residual", "gated")
CONFIRM_NEW = ("symres", "symres:nonet", "symres:nolib", "mixture", "mixture:stack")
PILOT_TASKS = (
    "lotka_volterra",
    "oscillator_inverse",
    "pendulum_magnet",
    "real_gas",
    "heat_exact",
    "cml_openmrg",
)
PILOT_VARIANTS = ("symres", "mixture", "mixture:stack", "residual")
V2_SUITES = ("v2pilot", "v2dev", "v2base", "v2abl", "v2curves", "v2confirm")

RUN_COLS = [
    "task", "variant", "family", "seed", "frac", "split", "nrmse", "rmse", "mae", "nbias", "r2", "n",
    "gate_mean", "epochs", "seconds", "n_train", "params", "key",
    "data_seed", "model_seed", "failed", "error", "support_mean", "alpha", "alpha_fallback",
    "branch_weights", "symbolic", "sym_precision", "sym_recall", "sym_f1", "sym_exact", "sym_coef_err",
    "sym_n_terms", "n_units", "cond", "max_rss_mb", "seconds_stage_a", "seconds_stage_b", "seconds_eval",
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
    fam, _, opt = variant.partition(":")
    if fam in ("symres", "mixture"):
        opts = SYMRES_OPTS if fam == "symres" else MIXTURE_OPTS
        if opt not in opts:
            raise ValueError(f"unknown {fam} variant {variant!r}; options: {sorted(k for k in opts if k)}")
        return fam, ModelConfig(**opts[opt])
    return variant, ModelConfig()


CONFIRM_DATA_SEEDS = (1001, 1002, 1003, 1004, 1005)
CONFIRM_STACK_FOLDS = 3


@dataclass(frozen=True)
class Job:
    task: str
    variant: str
    seed: int
    frac: float = 1.0
    data_seed: int = 0

    @property
    def key(self) -> str:
        k = f"{self.task}|{self.variant}|{self.seed}|{self.frac:g}"
        return k if self.data_seed == 0 else f"{k}|d{self.data_seed}"


_TASKS: dict = {}


def _task(name: str, data_seed: int = 0):
    from .. import tasks

    if (name, data_seed) not in _TASKS:
        _TASKS[(name, data_seed)] = tasks.get(name, data_seed=data_seed)
    return _TASKS[(name, data_seed)]


def max_rss_mb() -> float:
    """Peak resident memory of this process in MiB (macOS reports bytes,
    Linux kilobytes)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10


def _finite(res: FitResult) -> bool:
    return all(np.isfinite(p["y"]).all() for p in res.predictions.values())


def _symbolic_cols(task, family: str, res: FitResult) -> dict:
    """Stage-A summary columns and recovery scores against the true terms."""
    ex = res.extras
    if family not in ("symres", "mixture") or not ex:
        return {}
    from ..symbolic import flatten_terms, recovery, reference_coefficients

    out = {
        "alpha": ex.get("alpha"),
        "alpha_fallback": int(bool(ex.get("alpha_fallback"))),
        "symbolic": json.dumps(ex, default=float),
        "n_units": ex.get("n_units"),
        "cond": ex.get("cond"),
    }
    if task.true_terms:
        found = flatten_terms(ex.get("terms", {}))
        out.update(recovery(found, flatten_terms(task.true_terms), reference_coefficients(task)))
    return out


def run_job(job: Job, pred_dir: str | None = None) -> tuple[list[dict], list[dict]]:
    """Fit one job; return its rows for runs.csv and regimes.csv. A failed
    fit gives one row per split with `failed = 1` and the error."""
    import torch

    torch.set_num_threads(1)
    try:
        import sklearn

        sklearn.set_config(working_memory=64)
    except ImportError:
        pass
    err = ""
    seed = job.seed
    for attempt in range(2):
        try:
            task = _task(job.task, job.data_seed)
            if attempt == 0 and task.model_seed is not None:
                seed = task.model_seed
            used = seed + 100 * attempt
            return _job_rows(job, task, used, pred_dir)
        except Exception as e:  # recorded, not raised (amendment 1, A1)
            err = f"{type(e).__name__}: {e}"
    return _failed_rows(job, seed + 100, err), []


def _failed_rows(job: Job, used: int, err: str) -> list[dict]:
    """One row per split with `failed = 1`. The splits come from the task
    when it loads, else all four are written."""
    try:
        family = variant_spec(job.variant)[0]
    except Exception:
        family = ""
    splits = ["train", "val", "test", "ood"]
    try:
        data = _task(job.task, job.data_seed).load()
        splits = [s for s in splits if len(data.splits.get(s, [])) > 0]
    except Exception:
        pass
    base = {
        "task": job.task,
        "variant": job.variant,
        "family": family,
        "seed": job.seed,
        "frac": job.frac,
        "key": job.key,
        "data_seed": job.data_seed,
        "model_seed": used,
        "failed": 1,
        "error": err,
        "max_rss_mb": round(max_rss_mb(), 1),
    }
    return [{**base, "split": s, "nrmse": math.nan} for s in splits]


class _FitFailed(RuntimeError):
    pass


def _job_rows(job: Job, task, seed: int, pred_dir: str | None) -> tuple[list[dict], list[dict]]:
    """One attempt of a job with model seed `seed`: fit, summarise and save.
    Raises on any error or non-finite prediction."""
    data = task.load()
    family, mcfg = variant_spec(job.variant)
    if family == "mixture" and job.data_seed in CONFIRM_DATA_SEEDS:
        # Protocol amendment 1, A4: stacking folds reduced from 5 to 3 in the
        # confirmatory run after the pilot projection (deviation log).
        mcfg = replace(mcfg, stack_folds=CONFIRM_STACK_FOLDS)
    model = build_model(family, task, mcfg, seed=seed)
    res = fit(model, task, TrainConfig(seed=seed, train_fraction=job.frac))
    if not _finite(res):
        raise _FitFailed("non-finite predictions")
    used = seed
    base = {
        "task": job.task,
        "variant": job.variant,
        "family": family,
        "seed": job.seed,
        "frac": job.frac,
        "n_train": len(data.with_train_fraction(job.frac, used).splits["train"]),
        "key": job.key,
        "data_seed": job.data_seed,
        "model_seed": used,
        "failed": 0,
        "error": "",
        "max_rss_mb": round(max_rss_mb(), 1),
    }
    base.update(
        epochs=res.epochs,
        seconds=round(res.seconds, 2),
        params=json.dumps(res.physical_parameters),
        seconds_stage_a=round(res.timings.get("stage_a", 0.0), 2),
        seconds_stage_b=round(res.timings.get("stage_b", 0.0), 2),
        seconds_eval=round(res.timings.get("evaluate", 0.0), 2),
        **_symbolic_cols(task, family, res),
    )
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
        out: dict[str, np.ndarray] = {}
        for split in ("test", "ood"):
            for k, v in res.predictions.get(split, {}).items():
                out[f"{split}_{k}"] = v
            out[f"{split}_idx"] = data.splits[split]
        tag = "" if job.data_seed == 0 else f"__d{job.data_seed}"
        np.savez_compressed(Path(pred_dir) / f"{job.task}__{job.variant}{tag}.npz", **out)  # type: ignore[arg-type]
    return runs, regimes


def _worker(job: Job, pred_dir: str) -> tuple[str, list[dict], list[dict], str | None]:
    try:
        runs, regimes = run_job(job, pred_dir)
        return job.key, runs, regimes, None
    except Exception as e:  # report and go on with the other jobs
        return job.key, [], [], f"{type(e).__name__}: {e}"


ABL3 = ("oscillator_inverse", "heat_exact", "real_gas")


def _v2_jobs(
    suite: str,
    task_names: Sequence[str],
    seeds: Sequence[int],
    data_seeds: Sequence[int],
    pinn_from: Sequence[Path],
) -> list[Job]:
    names = list(task_names)

    def on(subset: Sequence[str]) -> list[str]:
        return [t for t in names if t in subset]

    jobs: list[Job] = []
    if suite == "v2pilot":
        jobs += [Job(t, v, s) for t in on(PILOT_TASKS) for v in PILOT_VARIANTS for s in seeds]
    elif suite == "v2dev":
        # Cut rule step 2b (DESIGN_V2 10, deviation log): D1 on model seeds 0-1.
        jobs += [Job(t, v, s) for t in names for v in DEV_MAIN for s in seeds if s in (0, 1)]
    elif suite == "v2base":
        variants = (*CORE, *(f"pinn@{w:g}" for w in PINN_WEIGHTS))
        jobs += [Job(t, v, s) for t in on(NEW_TASKS) for v in variants for s in seeds]
    elif suite == "v2abl":
        abl = ("symres:noortho", "symres:nosupport", "symres:noshrink", "symres:dense", "symres:libminus")
        # Cut rule step 2c: D3 on oscillator_inverse, heat_exact and real_gas only.
        abl3 = [t for t in on(ABL6) if t in ABL3]
        joint_tasks = [
            t for t in ("oscillator_inverse", "pendulum_drag_inverse", "heat_inverse") if t in ABL3
        ]
        jobs += [Job(t, v, s) for t in abl3 for v in abl for s in seeds]
        jobs += [
            Job(t, v, s)
            for t in on(joint_tasks)
            for v in ("symres:joint", "symres:joint-noortho")
            for s in seeds
        ]
        jobs += [Job(t, v, s) for t in abl3 for v in ("mixture:local", "mixture:nosym") for s in seeds]
    elif suite == "v2curves":
        jobs += [
            Job(t, v, s, f)
            for t in on(CURVE8)
            for v in ("symres",)  # cut rule step 2a: mixture dropped from D4
            for s in seeds
            for f in FRACTIONS
        ]
        jobs += [Job(t, v, s, f) for t in on(NEW_TASKS) for v in CORE for s in seeds for f in FRACTIONS]
    elif suite == "v2confirm":
        for t in on(SIMULATED):
            pinn = best_pinn_variant(list(pinn_from), t, required=True)
            variants = (*CONFIRM_FIXED, pinn, *CONFIRM_NEW) + (("symres:libminus",) if t in ORACLE else ())
            jobs += [Job(t, v, s, 1.0, d) for v in variants for s in seeds for d in data_seeds]
    else:
        raise ValueError(f"unknown suite {suite!r}")
    return jobs


def jobs_for(
    suite: str,
    task_names: Sequence[str],
    seeds: Sequence[int],
    out: Path | None = None,
    data_seeds: Sequence[int] = (0,),
    pinn_from: Sequence[Path] = (),
) -> list[Job]:
    """The jobs of a suite: "main", "pinn", "gate", "curves", or one of the
    V2 suites ("v2pilot", "v2dev", "v2base", "v2abl", "v2curves",
    "v2confirm"). `data_seeds` are crossed with `seeds` for "v2confirm"
    only; `pinn_from` lists the result folders that fix its PINN weight."""
    if suite in V2_SUITES:
        return _v2_jobs(suite, task_names, seeds, data_seeds, pinn_from)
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


def best_pinn_variant(out: Path | Sequence[Path], task: str, required: bool = False) -> str:
    """The PINN weight with the lowest mean validation NRMSE on `task`,
    over the runs.csv of one folder or the first folder that has the task.
    Without a result, "pinn@0.1", or a ValueError when `required` (the
    confirmatory run, protocol Section 3.3)."""
    folders = [out] if isinstance(out, Path) else list(out)
    df = pd.DataFrame()
    for f in folders:
        p = Path(f) / "runs.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p, usecols=["task", "variant", "split", "frac", "nrmse"])
        d = d[(d.task == task) & d.variant.str.startswith("pinn@") & (d.split == "val") & (d.frac == 1.0)]
        if not d.empty:
            df = d
            break
    if df.empty:
        if required:
            raise ValueError(
                f"no PINN validation result for {task!r} in {[str(f) for f in folders]}; "
                "the confirmatory PINN weight must come from the development runs"
            )
        return "pinn@0.1"
    return str(df.groupby("variant")["nrmse"].mean().idxmin())


def migrate_runs(path: Path) -> None:
    """Rewrite an existing runs.csv with fewer columns than `RUN_COLS` once,
    keeping every row; the new columns are empty."""
    if not path.exists():
        return
    header = pd.read_csv(path, nrows=0).columns.tolist()
    if header == RUN_COLS:
        return
    df = pd.read_csv(path)
    df.reindex(columns=RUN_COLS + [c for c in header if c not in RUN_COLS]).to_csv(path, index=False)


def expected_splits(job: Job) -> set[str]:
    """The split rows a finished job writes: those non-empty on its task."""
    data = _task(job.task, job.data_seed).load()
    return {s for s in ("train", "val", "test", "ood") if len(data.splits.get(s, [])) > 0}


def complete_keys(path: Path, jobs: Sequence[Job]) -> set[str]:
    """Keys of `jobs` with every expected split row in `path`. A job cut
    short while its rows were appended is not complete."""
    if not path.exists():
        return set()
    have = pd.read_csv(path, usecols=["key", "split"]).groupby("key")["split"].agg(set).to_dict()
    return {j.key for j in jobs if j.key in have and expected_splits(j) <= have[j.key]}


def drop_incomplete(path: Path, keys: set[str]) -> None:
    """Remove the rows of jobs about to be rerun, so a partial job is
    replaced rather than duplicated."""
    if not path.exists() or not keys:
        return
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    bad = df["key"].isin(keys)
    if bad.any():
        df[~bad].to_csv(path, index=False)


COST_FACTOR = {"symres": 3.0, "mixture": 6.0}


def expected_costs(jobs: Sequence[Job], sources: Sequence[Path]) -> dict[str, float]:
    """Expected seconds per job: the pilot median for the task and variant
    when present, else the median of the task in `results/benchmark` times
    3 (symres) or 6 (mixture), else the overall median."""
    frames = []
    for s in sources:
        p = Path(s) / "runs.csv"
        if p.exists():
            frames.append(pd.read_csv(p, usecols=["task", "variant", "family", "split", "seconds"]))
    if not frames:
        return {j.key: 1.0 for j in jobs}
    df = pd.concat(frames)
    df = df[df.split == "test"]
    by_var = df.groupby(["task", "variant"])["seconds"].median().to_dict()
    by_fam = df.groupby(["task", "family"])["seconds"].median().to_dict()
    overall = float(df["seconds"].median()) if len(df) else 1.0
    out = {}
    for j in jobs:
        fam = variant_spec(j.variant)[0]
        if (j.task, j.variant) in by_var:
            c = by_var[(j.task, j.variant)]
        elif fam in COST_FACTOR and (j.task, "residual") in by_fam:
            c = COST_FACTOR[fam] * by_fam[(j.task, "residual")]
        else:
            c = by_fam.get((j.task, fam), overall)
        out[j.key] = float(c) * j.frac
    return out


def run(
    jobs: Iterable[Job],
    out: Path,
    workers: int | None = None,
    log=print,
    cost_from: Sequence[Path] = (Path("results/v2_pilot"), Path("results/benchmark")),
) -> None:
    """Run the jobs not yet in `out/runs.csv`, in parallel processes,
    longest expected first."""
    out.mkdir(parents=True, exist_ok=True)
    pred_dir = out / "preds"
    pred_dir.mkdir(exist_ok=True)
    runs_p, reg_p, err_p = out / "runs.csv", out / "regimes.csv", out / "errors.csv"
    migrate_runs(runs_p)
    jobs = list(jobs)
    done = complete_keys(runs_p, jobs)
    todo = [j for j in jobs if j.key not in done]
    drop_incomplete(runs_p, {j.key for j in todo})
    cost = expected_costs(todo, cost_from)
    todo.sort(key=lambda j: -cost[j.key])
    if not todo:
        log("nothing to do")
        return
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    log(f"{len(todo)} jobs on {workers} workers")
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(_worker, j, str(pred_dir)): j for j in todo}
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

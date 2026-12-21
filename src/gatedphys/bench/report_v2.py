"""Reports of the V2 runs (DESIGN_V2 Section 9).

`write_dev` summarises the development suites (data seed 0) as development
evidence. `write_confirm` runs the confirmatory analysis of
`docs/protocol_v2.md` Sections 5 to 8, as amended by
`docs/protocol_v2_amendment1.md`, on `results/v2_confirm`:

- failed fits are counted and penalised, never dropped (A1);
- primary effects PR1 to PR3 pooled over tasks with Welch-Satterthwaite
  degrees of freedom, Holm at one-sided 0.025, PR1s by gatekeeping;
- task-level ratios with 95 % intervals and the 1.25 flag;
- sensitivity analyses: random effects, without `heat_exact`, a bootstrap
  over datasets (A3), per-dataset tables;
- the five secondary tests of A2 with Holm, and the secondary estimates;
- failure rates with Clopper-Pearson intervals and alpha fallbacks (A5).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .runner import CONFIRM_FIXED, CONFIRM_NEW, ORACLE, SIMULATED

CONFIRM_SEEDS = (1001, 1002, 1003, 1004, 1005)
ALPHA_FW = 0.025
MARGIN = math.log(1.10)
PRIMARY = (
    ("PR1", "symres", "residual", "ood", MARGIN),
    ("PR2", "symres", "residual", "test", MARGIN),
    ("PR3", "mixture", "gated", "ood", 0.0),
)
PARAM_TESTS = (
    ("S1b-zeta", "oscillator_inverse", "zeta"),
    ("S1b-omega", "oscillator_inverse", "omega"),
    ("S1b-gamma", "pendulum_drag_inverse", "gamma"),
)
TRUE_PARAMS = {"oscillator_inverse": {"zeta": 0.08, "omega": 2.5}, "pendulum_drag_inverse": {"gamma": 0.1}}


# ---------------------------------------------------------------- loading
def load_runs(out: Path) -> pd.DataFrame:
    """runs.csv with one row per key and split; `pinn@w` variants are
    labelled "pinn"."""
    df = pd.read_csv(out / "runs.csv")
    df = df.drop_duplicates(["key", "split"], keep="last")
    if "failed" not in df:
        df["failed"] = 0
    df["failed"] = df["failed"].fillna(0).astype(int)
    if "data_seed" not in df:
        df["data_seed"] = 0
    df["data_seed"] = df["data_seed"].fillna(0).astype(int)
    df["label"] = np.where(df.variant.str.startswith("pinn@"), "pinn", df.variant)
    return df


def planned_confirm(tasks: Sequence[str] = SIMULATED, seeds: Sequence[int] = CONFIRM_SEEDS) -> pd.DataFrame:
    """Every planned (task, data_seed, label) of the confirmatory run."""
    rows = []
    for t in tasks:
        labels = (*CONFIRM_FIXED, "pinn", *CONFIRM_NEW) + (("symres:libminus",) if t in ORACLE else ())
        rows += [{"task": t, "data_seed": d, "label": v} for v in labels for d in seeds]
    return pd.DataFrame(rows)


def penalised_nrmse(
    df: pd.DataFrame, plan: pd.DataFrame, splits: Sequence[str] = ("test", "ood")
) -> pd.DataFrame:
    """NRMSE per (task, data_seed, label, split) with failures (failed rows
    and planned fits with no row) replaced by max(2 NRMSE_physics,
    1.5 NRMSE_worst) of the cell (amendment 1, A1)."""
    rows = []
    for split in splits:
        d = df[df.split == split].set_index(["task", "data_seed", "label"])
        for (t, s), g in plan.groupby(["task", "data_seed"]):
            vals = {}
            for v in g.label:
                if (t, s, v) in d.index:
                    r = d.loc[(t, s, v)]
                    r = r.iloc[-1] if isinstance(r, pd.DataFrame) else r
                    ok = not int(r["failed"]) and np.isfinite(r["nrmse"])
                    vals[v] = (float(r["nrmse"]) if ok else math.nan, not ok)
                else:
                    vals[v] = (math.nan, True)
            good = [x for x, f in vals.values() if not f]
            worst = max(good) if good else math.nan
            phys = vals.get("physics", (math.nan, True))
            for v, (x, failed) in vals.items():
                if failed:
                    cand = [1.5 * worst]
                    if not phys[1]:
                        cand.append(2 * phys[0])
                    x = float(np.nanmax(cand)) if np.isfinite(cand).any() else math.nan
                rows.append(
                    {"task": t, "data_seed": s, "label": v, "split": split, "nrmse": x, "failed": failed}
                )
    return pd.DataFrame(rows)


class IncompleteRun(ValueError):
    """The confirmatory results cannot be analysed as preregistered."""


def check_penalty_cells(pen: pd.DataFrame) -> None:
    """Every (task, data_seed, split) cell with a failure needs a successful
    `physics` fit and at least one other successful fit, so that the A1
    penalty is defined. Raises `IncompleteRun` listing the cells that do not."""
    bad = []
    for (t, s, split), g in pen.groupby(["task", "data_seed", "split"]):
        if not g.failed.any():
            continue
        phys_ok = bool(((g.label == "physics") & ~g.failed).any())
        if not phys_ok or (~g.failed).sum() < 2 or not np.isfinite(g.nrmse).all():
            bad.append(f"{t}/d{s}/{split}")
    if bad:
        raise IncompleteRun(
            "the A1 failure penalty is undefined on these cells (no successful physics fit, "
            f"or no other successful fit): {', '.join(bad)}"
        )


def failure_rate(pen: pd.DataFrame, label: str, tasks: Sequence[str] | None = None) -> str:
    """'k/n [lo, hi]' for `label` on the test split, Clopper-Pearson 95 %."""
    g = pen[(pen.split == "test") & (pen.label == label)]
    if tasks is not None:
        g = g[g.task.isin(tasks)]
    k, n = int(g.failed.sum()), len(g)
    lo, hi = clopper_pearson(k, n)
    return f"{k}/{n} [{_f(lo, 2)}, {_f(hi, 2)}]"


# ---------------------------------------------------------------- effects
def task_differences(pen: pd.DataFrame, a: str, b: str, split: str) -> pd.DataFrame:
    """Per task and dataset, d = log NRMSE_a - log NRMSE_b."""
    p = pen[pen.split == split].pivot_table(index=["task", "data_seed"], columns="label", values="nrmse")
    if a not in p or b not in p:
        return pd.DataFrame(columns=["task", "data_seed", "d"])
    d = (np.log(p[a]) - np.log(p[b])).rename("d").reset_index()
    return d.dropna()


def pooled_effect(d: pd.DataFrame) -> dict:
    """Delta = mean over tasks of the per-task mean difference, SE =
    (1/T) sqrt(sum v_t / n_t), Welch-Satterthwaite degrees of freedom."""
    g = d.groupby("task")["d"]
    m, v, n = g.mean(), g.var(ddof=1), g.count()
    T = len(m)
    if T == 0:
        return {"delta": math.nan, "se": math.nan, "df": math.nan, "T": 0}
    v = v.fillna(0.0)
    w = v / n
    se = math.sqrt(w.sum()) / T
    den = ((w**2) / (n - 1).clip(lower=1)).sum()
    df = float(w.sum() ** 2 / den) if den > 0 else float("inf")
    return {"delta": float(m.mean()), "se": se, "df": df, "T": T}


def p_less(delta: float, se: float, df: float, null: float) -> float:
    """One-sided p for H0: Delta >= null against Delta < null."""
    if not np.isfinite(se) or se == 0:
        return 0.0 if delta < null else 1.0
    return float(stats.t.cdf((delta - null) / se, df))


def holm(pvals: dict[str, float], alpha: float = ALPHA_FW) -> dict[str, tuple[bool, float]]:
    """Holm's step-down procedure: {id: (rejected, the level it was tested at)}."""
    order = sorted(pvals, key=lambda k: pvals[k])
    k = len(order)
    out: dict[str, tuple[bool, float]] = {}
    stop = False
    for i, h in enumerate(order):
        level = alpha / (k - i)
        rej = not stop and pvals[h] <= level
        stop = stop or not rej
        out[h] = (rej, level)
    return out


def task_ratios(d: pd.DataFrame) -> pd.DataFrame:
    """Per task, exp(mean d) with its 95 % t-interval."""
    rows = []
    for t, g in d.groupby("task"):
        x = g["d"].to_numpy()
        m = x.mean()
        h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else math.nan
        rows.append(
            {
                "task": t,
                "ratio": math.exp(m),
                "lo": math.exp(m - h),
                "hi": math.exp(m + h),
                "flag": bool(np.isfinite(h) and math.exp(m + h) > 1.25),
            }
        )
    return pd.DataFrame(rows)


def random_effects(d: pd.DataFrame) -> dict:
    """t-interval over the per-task means, T - 1 degrees of freedom."""
    m = d.groupby("task")["d"].mean().to_numpy()
    if len(m) < 2:
        return {"ratio": math.nan, "lo": math.nan, "hi": math.nan}
    h = stats.t.ppf(0.975, len(m) - 1) * m.std(ddof=1) / math.sqrt(len(m))
    return {"ratio": math.exp(m.mean()), "lo": math.exp(m.mean() - h), "hi": math.exp(m.mean() + h)}


def bootstrap(d: pd.DataFrame, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Percentile interval of the pooled ratio, resampling the datasets of
    each task independently (amendment 1, A3)."""
    rng = np.random.default_rng(seed)
    groups = [g["d"].to_numpy() for _, g in d.groupby("task")]
    if not groups:
        return {"lo": math.nan, "hi": math.nan}
    est = np.zeros(n_boot)
    for x in groups:
        idx = rng.integers(0, len(x), (n_boot, len(x)))
        est += x[idx].mean(1)
    est /= len(groups)
    return {"lo": float(np.exp(np.quantile(est, 0.025))), "hi": float(np.exp(np.quantile(est, 0.975)))}


def clopper_pearson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def one_sample_p(x: np.ndarray, null: float, side: str) -> float:
    """One-sided t-test of the mean of x; side "less" tests H0 mean >= null,
    "greater" tests H0 mean <= null."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return math.nan
    se = x.std(ddof=1) / math.sqrt(len(x))
    if se == 0:
        return 0.0 if (x.mean() < null if side == "less" else x.mean() > null) else 1.0
    t = (x.mean() - null) / se
    return float(stats.t.cdf(t, len(x) - 1) if side == "less" else stats.t.sf(t, len(x) - 1))


# --------------------------------------------------------- secondary items
def _rel_error(r: pd.Series, param: str, true: float) -> float:
    params = json.loads(r.params) if isinstance(r.params, str) else {}
    return abs(params[param] - true) / true if param in params else math.nan


def param_errors(
    df: pd.DataFrame, task: str, param: str, labels: Sequence[str], plan: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Relative parameter error per dataset for `labels`. A failed or
    missing planned fit gets max(1, 1.5 e_worst), with e_worst the largest
    error among all planned variants of the cell that did not fail and
    report the parameter (amendment 1, A1)."""
    true = TRUE_PARAMS[task][param]
    plan = planned_confirm() if plan is None else plan
    planned = plan[plan.task == task].label.unique().tolist()
    d = df[(df.task == task) & (df.split == "test")]
    rows = []
    for s in CONFIRM_SEEDS:
        cell = d[d.data_seed == s]
        errs: dict[str, float] = {}
        failed: dict[str, bool] = {}
        for v in set(planned) | set(labels):
            r = cell[cell.label == v]
            failed[v] = r.empty or bool(int(r.failed.iloc[-1]))
            errs[v] = math.nan if failed[v] else _rel_error(r.iloc[-1], param, true)
        good = [errs[v] for v in planned if not failed[v] and np.isfinite(errs[v])]
        worst = max(good) if good else 1.0
        for v in labels:
            e = max(1.0, 1.5 * worst) if failed[v] else errs[v]
            rows.append({"data_seed": s, "label": v, "err": e, "failed": failed[v]})
    return pd.DataFrame(rows)


def secondary_tests(
    df: pd.DataFrame, pen: pd.DataFrame, plan: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, dict]:
    """The five tests of amendment 1, A2, with Holm at 0.025, each with the
    failure rates of the two compared variants on its task."""
    rows = []
    for hid, task, param in PARAM_TESTS:
        e = param_errors(df, task, param, ["symres", "residual"], plan).pivot(
            index="data_seed", columns="label", values="err"
        )
        x = (
            (e["symres"] - e["residual"]).dropna().to_numpy()
            if {"symres", "residual"} <= set(e)
            else np.array([])
        )
        rows.append(
            {
                "id": hid,
                "mean": float(np.mean(x)) if len(x) else math.nan,
                "p": one_sample_p(x, 0.0, "less"),
                "n": len(x),
                "fail_a": failure_rate(pen, "symres", [task]),
                "fail_b": failure_rate(pen, "residual", [task]),
            }
        )
    d3 = task_differences(pen[pen.task == "pendulum_magnet"], "symres", "residual", "ood")["d"].to_numpy()
    rows.append(
        {
            "id": "S3",
            "mean": float(np.mean(d3)) if len(d3) else math.nan,
            "p": one_sample_p(d3, MARGIN, "less"),
            "n": len(d3),
            "fail_a": failure_rate(pen, "symres", ["pendulum_magnet"]),
            "fail_b": failure_rate(pen, "residual", ["pendulum_magnet"]),
        }
    )
    d4 = task_differences(pen[pen.task == "heat_exact"], "symres", "physics", "ood")["d"].to_numpy()
    p_low = one_sample_p(d4, -MARGIN, "greater")
    p_high = one_sample_p(d4, MARGIN, "less")
    rows.append(
        {
            "id": "S4",
            "mean": float(np.mean(d4)) if len(d4) else math.nan,
            "p": float(np.nanmax([p_low, p_high])) if len(d4) else math.nan,
            "n": len(d4),
            "fail_a": failure_rate(pen, "symres", ["heat_exact"]),
            "fail_b": failure_rate(pen, "physics", ["heat_exact"]),
        }
    )
    tab = pd.DataFrame(rows)
    ps = {r.id: (r.p if np.isfinite(r.p) else 1.0) for r in tab.itertuples()}
    h = holm(ps)
    tab["level"] = tab.id.map(lambda k: h[k][1])
    tab["rejected"] = tab.id.map(lambda k: h[k][0])
    # manipulation check: residual gamma error on pendulum_drag_inverse
    e = param_errors(df, "pendulum_drag_inverse", "gamma", ["residual"], plan)["err"].to_numpy()
    if len(e) > 1:
        half = stats.t.ppf(0.975, len(e) - 1) * e.std(ddof=1) / math.sqrt(len(e))
        check = {
            "mean": float(e.mean()),
            "lo": float(e.mean() - half),
            "diagnostic": bool(e.mean() - half >= 0.10),
        }
    else:
        check = {"mean": math.nan, "lo": math.nan, "diagnostic": False}
    return tab, check


def mean_ci(x: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return math.nan, math.nan, math.nan
    if len(x) == 1:
        return float(x[0]), math.nan, math.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


# ---------------------------------------------------------------- writing
def _f(x: float, nd: int = 3) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _table(df: pd.DataFrame, nd: int = 3) -> str:
    if df.empty:
        return "(no rows)\n"
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(_f(v, nd) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out) + "\n"


def confirm_analysis(
    df: pd.DataFrame, ovb: pd.DataFrame | None = None, checks: dict[str, pd.DataFrame] | None = None
) -> dict:
    """Every quantity of the confirmatory report, as tables and numbers."""
    df = df[(df.frac == 1.0) & df.data_seed.isin(CONFIRM_SEEDS)]
    # the plan is fixed by the protocol, not by the rows present (A1)
    plan = planned_confirm()
    pen = penalised_nrmse(df, plan)
    check_penalty_cells(pen)
    res: dict = {"plan": plan, "pen": pen}
    prim, pvals = [], {}
    diffs = {}
    for hid, a, b, split, null in PRIMARY:
        d = task_differences(pen, a, b, split)
        diffs[hid] = d
        e = pooled_effect(d)
        p = p_less(e["delta"], e["se"], e["df"], null)
        pvals[hid] = p if np.isfinite(p) else 1.0
        h = stats.t.ppf(0.975, e["df"]) * e["se"] if np.isfinite(e["se"]) else math.nan
        prim.append(
            {
                "id": hid,
                "comparison": f"{a} / {b}",
                "split": split,
                "ratio": math.exp(e["delta"]),
                "lo": math.exp(e["delta"] - h),
                "hi": math.exp(e["delta"] + h),
                "df": e["df"],
                "null_ratio": math.exp(null),
                "p": p,
                "fail_a": failure_rate(pen, a),
                "fail_b": failure_rate(pen, b),
            }
        )
    h = holm(pvals)
    for r in prim:
        r["level"], r["rejected"] = h[r["id"]][1], h[r["id"]][0]
    tab = pd.DataFrame(prim)
    pr1 = tab[tab.id == "PR1"].iloc[0]
    e = pooled_effect(diffs["PR1"])
    p1s = p_less(e["delta"], e["se"], e["df"], 0.0)
    res["pr1s"] = {
        "p": p1s,
        "level": pr1.level,
        "tested": bool(pr1.rejected),
        "rejected": bool(pr1.rejected and p1s <= pr1.level),
    }
    res["primary"] = tab
    res["task_ratios"] = {hid: task_ratios(d) for hid, d in diffs.items()}
    res["sensitivity"] = {
        hid: {
            "random_effects": random_effects(d),
            "without_heat_exact": pooled_effect(d[d.task != "heat_exact"]),
            "bootstrap": bootstrap(d),
        }
        for hid, d in diffs.items()
    }
    res["per_dataset"] = {
        hid: d.pivot(index="task", columns="data_seed", values="d") for hid, d in diffs.items()
    }
    res["secondary"], res["manipulation"] = secondary_tests(df, pen, plan)
    # S1b estimates with symres:nonet next to symres (protocol Section 6)
    pe = []
    for _hid, task, param in PARAM_TESTS:
        labs = ["symres", "symres:nonet", "residual", "physics"]
        e = param_errors(df, task, param, labs, plan)
        for v in labs:
            g = e[e.label == v]
            m, lo, hi = mean_ci(g.err.to_numpy())
            pe.append(
                {
                    "task": task,
                    "param": param,
                    "variant": v,
                    "rel_err": m,
                    "lo": lo,
                    "hi": hi,
                    "failures": failure_rate(pen, v, [task]),
                }
            )
    res["param_errors"] = pd.DataFrame(pe)
    res["per_dataset_runs"] = per_dataset_table(df, pen, plan)
    # S1a: recovery on oracle tasks
    rec = []
    for t in ORACLE:
        for v in ("symres", "symres:nonet"):
            g = df[(df.task == t) & (df.label == v) & (df.split == "test") & (df.failed == 0)]
            for col in ("sym_f1", "sym_coef_err"):
                if col in g:
                    m, lo, hi = mean_ci(g[col].to_numpy(float))
                    rec.append(
                        {
                            "task": t,
                            "variant": v,
                            "metric": col,
                            "mean": m,
                            "lo": lo,
                            "hi": hi,
                            "failures": failure_rate(pen, v, [t]),
                        }
                    )
    res["recovery"] = pd.DataFrame(rec)
    # S2: misspecified library
    s2 = []
    for t in ORACLE:
        d = task_differences(pen[pen.task == t], "symres:libminus", "residual", "ood")["d"].to_numpy()
        m, lo, hi = mean_ci(d)
        s2.append(
            {
                "task": t,
                "ood_ratio": math.exp(m) if np.isfinite(m) else math.nan,
                "lo": math.exp(lo) if np.isfinite(lo) else math.nan,
                "hi": math.exp(hi) if np.isfinite(hi) else math.nan,
                "failures": failure_rate(pen, "symres:libminus", [t]),
            }
        )
    res["libminus"] = pd.DataFrame(s2)
    if ovb is not None and not ovb.empty:
        g = ovb[ovb.variant == "symres:libminus"].copy()
        g["abs_diff"] = (g["measured"] - g["predicted"]).abs()
        res["ovb"] = (
            g.groupby(["task", "name"])["abs_diff"]
            .apply(lambda x: pd.Series(mean_ci(x.to_numpy()), index=["mean", "lo", "hi"]))
            .unstack()
        )
    # S5: matched baselines
    s5 = []
    for a, b in (("symres", "symres:nonet"), ("symres", "symres:nolib"), ("mixture", "mixture:stack")):
        for split in ("test", "ood"):
            e = pooled_effect(task_differences(pen, a, b, split))
            hh = stats.t.ppf(0.975, e["df"]) * e["se"] if np.isfinite(e["se"]) else math.nan
            s5.append(
                {
                    "comparison": f"{a} / {b}",
                    "split": split,
                    "ratio": math.exp(e["delta"]),
                    "lo": math.exp(e["delta"] - hh),
                    "hi": math.exp(e["delta"] + hh),
                    "fail_a": failure_rate(pen, a),
                    "fail_b": failure_rate(pen, b),
                }
            )
    res["matched"] = pd.DataFrame(s5)
    # S6 and failure rates
    fr = []
    for v, g in pen[pen.split == "test"].groupby("label"):
        k, n = int(g.failed.sum()), len(g)
        lo, hi = clopper_pearson(k, n)
        fb = df[(df.label == v) & (df.split == "test")]
        n_fb = int(fb["alpha_fallback"].fillna(0).astype(int).sum()) if "alpha_fallback" in fb else 0
        fr.append(
            {
                "variant": v,
                "failed": k,
                "planned": n,
                "rate": k / n if n else math.nan,
                "lo": lo,
                "hi": hi,
                "alpha_fallback": n_fb,
            }
        )
    res["failures"] = pd.DataFrame(fr)
    res["fallbacks"] = fallback_counts(df, plan)
    res.update(s6_tables(df, checks))
    return res


def fallback_counts(df: pd.DataFrame, plan: pd.DataFrame) -> pd.DataFrame:
    """Flagged alpha fallbacks per task and variant (amendment 1, A5)."""
    staged = [v for v in plan.label.unique() if v.startswith(("symres", "mixture"))]
    g = df[(df.split == "test") & df.label.isin(staged) & (df.failed == 0)]
    fb = g.get("alpha_fallback", pd.Series(0, index=g.index)).fillna(0).astype(int)
    return (
        g.assign(alpha_fallback=fb)
        .groupby(["task", "label"])["alpha_fallback"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "fallbacks", "count": "fits"})
        .reset_index()
    )


PER_DATASET_COLS = (
    "params",
    "alpha",
    "alpha_fallback",
    "n_units",
    "cond",
    "seconds",
    "max_rss_mb",
    "error",
)


def per_dataset_table(df: pd.DataFrame, pen: pd.DataFrame, plan: pd.DataFrame) -> pd.DataFrame:
    """Per task, dataset and variant (protocol Section 8): penalised test and
    OOD NRMSE, the failure flag, physical parameters, active terms, the
    selected candidate and its CV error, alpha, stacking weights, units,
    condition number, run time and peak memory."""
    p = pen.pivot_table(index=["task", "data_seed", "label"], columns="split", values="nrmse")
    p.columns = [f"nrmse_{c}" for c in p.columns]
    f = pen[pen.split == "test"].set_index(["task", "data_seed", "label"])["failed"]
    out = plan.set_index(["task", "data_seed", "label"]).join(p).join(f.rename("failed"))
    t = df[df.split == "test"].drop_duplicates(["task", "data_seed", "label"], keep="last")
    t = t.set_index(["task", "data_seed", "label"])
    cols = [c for c in PER_DATASET_COLS if c in t]
    out = out.join(t[cols])
    sym = t["symbolic"] if "symbolic" in t else pd.Series(dtype=object)
    extra = []
    for idx in out.index:
        js = sym.get(idx) if idx in sym.index else None
        d = json.loads(js) if isinstance(js, str) else {}
        sel = [c for c in d.get("candidates", []) if c.get("selected")]
        extra.append(
            {
                "terms": json.dumps(d.get("terms")) if d.get("terms") else "",
                "selected_tau": sel[0].get("tau") if sel else None,
                "selected_cv_mse": sel[0].get("cv_mse") if sel else None,
                "w_bar": json.dumps(d["w_bar"]) if "w_bar" in d else "",
                "rank_T": d.get("rank_T"),
                "projection_share": d.get("projection_share"),
            }
        )
    return out.reset_index().join(pd.DataFrame(extra))


def _sym(df: pd.DataFrame) -> list[tuple[pd.Series, dict]]:
    out = []
    for _, r in df.iterrows():
        js = r.get("symbolic")
        out.append((r, json.loads(js) if isinstance(js, str) else {}))
    return out


def s6_tables(df: pd.DataFrame, checks: dict[str, pd.DataFrame] | None) -> dict[str, pd.DataFrame]:
    """S6 mechanism checks: kappa per split, kappa by distance bin and the
    mixture weights on rows with kappa below 0.1 (from `v2_checks`), the
    projection share, term selection frequencies, and the stage-A design."""
    res: dict[str, pd.DataFrame] = {}
    staged = df[df.label.isin(["symres", "symres:nonet", "mixture"]) & (df.failed == 0)]
    if "support_mean" in staged:
        res["kappa"] = (
            staged[staged.label.isin(["symres", "mixture"])]
            .groupby(["label", "split"])["support_mean"]
            .describe()[["count", "mean", "25%", "50%", "75%"]]
            .reset_index()
        )
    design, terms = [], []
    for r, d in _sym(staged[staged.split == "test"]):
        design.append(
            {
                "task": r.task,
                "label": r.label,
                "n_units": d.get("n_units"),
                "rank_T": d.get("rank_T"),
                "cond": d.get("cond"),
                "projection_share": d.get("projection_share"),
            }
        )
        for t in d.get("support", []):
            terms.append({"task": r.task, "label": r.label, "term": t})
    if design:
        dd = pd.DataFrame(design)
        for c in ("n_units", "rank_T", "cond", "projection_share"):
            dd[c] = pd.to_numeric(dd[c], errors="coerce")
        res["design"] = (
            dd.groupby(["task", "label"])
            .agg(
                n_units=("n_units", "median"),
                rank_T=("rank_T", "median"),
                cond_median=("cond", "median"),
                cond_max=("cond", "max"),
                projection_share=("projection_share", "mean"),
            )
            .reset_index()
        )
    if terms:
        n = staged[staged.split == "test"].groupby(["task", "label"]).size().rename("fits")
        res["terms"] = (
            pd.DataFrame(terms)
            .groupby(["task", "label", "term"])
            .size()
            .rename("selected")
            .reset_index()
            .join(n, on=["task", "label"])
        )
    for name in ("kappa_distance", "mixture_low_kappa"):
        if checks and name in checks and not checks[name].empty:
            c = checks[name]
            if "data_seed" in c:
                c = c[c.data_seed.isin(CONFIRM_SEEDS)]
            if name == "kappa_distance":
                c = (
                    c.groupby(["variant", "split", "distance_bin"])
                    .apply(
                        lambda g: pd.Series(
                            {"n": g.n.sum(), "kappa_mean": np.average(g.kappa_mean, weights=g.n)}
                        )
                    )
                    .reset_index()
                )
            res[name] = c
    return res


def write_confirm(out: Path, doc: Path) -> dict:
    """The confirmatory report (run once, after the confirmatory run)."""
    df = load_runs(out)
    cdir = out / "checks"
    checks = {p.stem: pd.read_csv(p) for p in cdir.glob("*.csv")} if cdir.exists() else {}
    res = confirm_analysis(df, checks.get("ovb"), checks)
    res["per_dataset_runs"].to_csv(out / "confirm_per_dataset.csv", index=False)
    L = [
        "# V2 confirmatory results",
        "",
        "Analysis of `docs/protocol_v2.md` Sections 5 to 8 with amendment 1, on "
        f"`{out}`. NRMSE values are failure-penalised (amendment A1). Results on "
        "`real_gas` measure density extrapolation on unseen isotherms (A6).",
        "",
    ]
    L += ["## Primary outcomes", "", _table(res["primary"].drop(columns=[]), 4)]
    p1s = res["pr1s"]
    L += [
        f"PR1s (superiority, gatekeeping): tested = {p1s['tested']}, p = {_f(p1s['p'], 4)}, "
        f"level = {_f(p1s['level'], 4)}, rejected = {p1s['rejected']}.",
        "",
    ]
    for hid, t in res["task_ratios"].items():
        L += [f"### Task-level ratios, {hid}", "", _table(t)]
    L += ["## Sensitivity analyses", ""]
    for hid, s in res["sensitivity"].items():
        re_, wo, bs = s["random_effects"], s["without_heat_exact"], s["bootstrap"]
        L.append(
            f"- {hid}: random effects {_f(re_['ratio'])} [{_f(re_['lo'])}, {_f(re_['hi'])}]; "
            f"without heat_exact {_f(math.exp(wo['delta']))}; bootstrap interval "
            f"[{_f(bs['lo'])}, {_f(bs['hi'])}]."
        )
    L.append("")
    for hid, t in res["per_dataset"].items():
        L += [f"### Per-dataset log ratios, {hid}", "", _table(t.reset_index().rename(columns=str))]
    L += ["## Secondary tests (amendment A2)", "", _table(res["secondary"], 4)]
    m = res["manipulation"]
    L += [
        f"Manipulation check on `pendulum_drag_inverse`: residual gamma error {_f(m['mean'])}, lower "
        f"95 % bound {_f(m['lo'])}; diagnostic for absorption: {m['diagnostic']}.",
        "",
    ]
    L += ["## Recovery on oracle-library tasks (S1a)", "", _table(res["recovery"])]
    L += [
        "## Relative physical-parameter errors (S1b estimates)",
        "",
        "Failure-penalised (A1); `symres:nonet` is shown next to `symres`.",
        "",
        _table(res["param_errors"]),
    ]
    L += ["## Misspecified library (S2)", "", _table(res["libminus"])]
    if "ovb" in res:
        L += ["Measured minus predicted parameter bias (absolute):", "", _table(res["ovb"].reset_index())]
    L += ["## Matched baselines (S5)", "", _table(res["matched"])]
    L += ["## Failures and alpha fallbacks", "", _table(res["failures"])]
    L += ["### Alpha fallbacks per task and variant (A5)", "", _table(res["fallbacks"])]
    L += ["## Mechanism checks (S6)", ""]
    titles = {
        "kappa": "Kappa per split",
        "kappa_distance": "Kappa by distance bin (distance over the kernel radius)",
        "mixture_low_kappa": "Mixture weights on OOD rows with kappa < 0.1 against the stacking weights",
        "design": "Stage-A design and projection share",
        "terms": "Selection frequency of library terms over datasets",
    }
    for k, title in titles.items():
        if k in res:
            L += [f"### {title}", "", _table(res[k])]
        else:
            L += [f"### {title}", "", "Not available: run `python -m gatedphys.bench.v2_checks` first.", ""]
    L += ["## Per task, dataset and variant", ""]
    pdr = res["per_dataset_runs"]
    for t, g in pdr.groupby("task"):
        tab = g.pivot_table(index="label", columns="data_seed", values=["nrmse_test", "nrmse_ood"])
        tab.columns = [f"{a[6:]} d{b}" for a, b in tab.columns]
        L += [f"### {t}", "", _table(tab.reset_index())]
    L += [f"All Section 8 columns per fit are in `{out / 'confirm_per_dataset.csv'}`.", ""]
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text("\n".join(L) + "\n")
    return res


# ------------------------------------------------------------ development
DEV_CHECKS = ("D1", "D2", "D3", "D4", "D5", "D6", "D7")


def dev_checks(df: pd.DataFrame, ovb: pd.DataFrame | None = None) -> pd.DataFrame:
    """The development hypotheses D1 to D7 of protocol Section 9, per seed."""

    def nr(t, v, split, frac=1.0):
        g = df[
            (df.task == t) & (df.variant == v) & (df.split == split) & (df.frac == frac) & (df.failed == 0)
        ]
        return g.set_index("seed")["nrmse"]

    rows = []

    def ratio_check(cid, t, split, frac, tol, ref="physics"):
        a, b = nr(t, "symres", split, frac), nr(t, ref, split, frac)
        r = (a / b).dropna()
        rows.append(
            {
                "check": cid,
                "value": float(r.mean()) if len(r) else math.nan,
                "pass": bool(len(r) and (r <= 1 + tol).all() and (cid != "D1" or (r >= 1 - tol).all())),
            }
        )

    ratio_check("D1", "heat_exact", "ood", 1.0, 0.10)
    g = df[
        (df.task == "oscillator_inverse") & (df.variant == "symres") & (df.split == "test") & (df.frac == 1.0)
    ]
    ok = []
    for r in g.itertuples():
        sym = json.loads(r.symbolic) if isinstance(r.symbolic, str) else {}
        par = json.loads(r.params) if isinstance(r.params, str) else {}
        ok.append(
            "v:x^3" in sym.get("support", [])
            and abs(par.get("zeta", 0) / 0.08 - 1) <= 0.15
            and abs(par.get("omega", 0) / 2.5 - 1) <= 0.05
        )
    rows.append(
        {"check": "D2", "value": float(np.mean(ok)) if ok else math.nan, "pass": bool(ok) and all(ok)}
    )
    g = df[(df.task == "pendulum_drag") & (df.variant == "symres") & (df.split == "test") & (df.frac == 1.0)]
    ok = [
        json.loads(s).get("support", []) == ["omega:omega|omega|"] for s in g.symbolic if isinstance(s, str)
    ]
    rows.append(
        {"check": "D3", "value": float(np.mean(ok)) if ok else math.nan, "pass": bool(ok) and all(ok)}
    )
    ratio_check("D4", "rain_sensor", "ood", 1.0, 0.10)
    ratio_check("D5", "nasa_battery", "test", 0.05, 0.20)
    g = df[(df.task == "real_gas") & (df.variant == "mixture") & (df.split == "test") & (df.frac == 1.0)]
    ws = [json.loads(s).get("w_bar", {}).get("vdw", math.nan) for s in g.symbolic if isinstance(s, str)]
    rows.append(
        {
            "check": "D6",
            "value": float(np.mean(ws)) if ws else math.nan,
            "pass": bool(ws) and all(w > 0.5 for w in ws),
        }
    )
    if ovb is not None and not ovb.empty:
        # The development run fits no physics-only model on these tasks;
        # symres:libminus (the prior with the true terms removed from the
        # library) is the omitted-variable case there (deviation log).
        g = ovb[ovb.variant.isin(["physics", "symres:libminus"])]
        same = np.sign(g["measured"]) == np.sign(g["predicted"])
        rows.append(
            {
                "check": "D7",
                "value": float(same.mean()) if len(g) else math.nan,
                "pass": bool(len(g)) and bool(same.all()),
            }
        )
    else:
        rows.append({"check": "D7", "value": math.nan, "pass": False})
    return pd.DataFrame(rows)


def write_dev(out: Path, doc: Path, bench: Path = Path("results/benchmark")) -> pd.DataFrame:
    """The development report: every V2 suite on data seed 0, labelled as
    development evidence, with the first five families for context."""
    df = load_runs(out)
    df = df[df.data_seed == 0]
    ctx = load_runs(bench) if (bench / "runs.csv").exists() else pd.DataFrame()
    L = [
        "# V2 development results",
        "",
        "Development evidence (protocol Section 1): data seed 0, the existing splits. These runs debug "
        "the models and check mechanisms; they confirm nothing.",
        "",
    ]
    full = df[(df.frac == 1.0) & (df.failed == 0)]
    for split in ("test", "ood"):
        t = full[full.split == split].groupby(["task", "variant"])["nrmse"].mean().unstack()
        if not ctx.empty:
            c = ctx[(ctx.frac == 1.0) & (ctx.split == split) & ctx.variant.isin(CONFIRM_FIXED)]
            c = c.groupby(["task", "variant"])["nrmse"].mean().unstack().add_prefix("v1:")
            t = t.join(c, how="left")
        L += [f"## Mean NRMSE over seeds, {split}", "", _table(t.reset_index().rename(columns=str))]
    rec = full[(full.split == "test") & full.sym_f1.notna()] if "sym_f1" in full else pd.DataFrame()
    if not rec.empty:
        r = rec.groupby(["task", "variant"])[["sym_f1", "sym_exact", "sym_coef_err", "sym_n_terms"]].mean()
        L += ["## Recovery", "", _table(r.reset_index())]
    ovb_p = out / "checks" / "ovb.csv"
    cdf = df
    if not ctx.empty:
        # The prior of the existing tasks was fitted in the first benchmark
        # only; D1, D4 and D5 compare against it there.
        have = set(df.loc[df.variant == "physics", "task"])
        phys = ctx[(ctx.variant == "physics") & ~ctx.task.isin(have)].copy()
        if "failed" not in phys:
            phys["failed"] = 0
        phys["failed"] = phys["failed"].fillna(0)
        cdf = pd.concat([df, phys], ignore_index=True)
    checks = dev_checks(cdf, pd.read_csv(ovb_p) if ovb_p.exists() else None)
    L += ["## Development hypotheses D1 to D7", "", _table(checks)]
    if "failed" in df:
        f = df[df.split == "test"].groupby("variant")["failed"].agg(["sum", "count"]).reset_index()
        L += ["## Failed fits", "", _table(f)]
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text("\n".join(L) + "\n")
    return checks

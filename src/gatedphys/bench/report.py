"""Tables, figures and the results page from a benchmark output folder."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..metrics import mean_ci

FAMILY_LABEL = {
    "physics": "physics only",
    "nn": "NN only",
    "residual": "residual hybrid",
    "gated": "gated hybrid",
    "pinn": "PINN",
}
ORDER = ["physics", "nn", "residual", "gated", "pinn"]
COLORS = {"physics": "#4C72B0", "nn": "#8C8C8C", "residual": "#55A868", "gated": "#C44E52", "pinn": "#8172B2"}


# ---------------------------------------------------------------- tables
def load(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs = pd.read_csv(out / "runs.csv")
    runs = runs.drop_duplicates(["key", "split"], keep="last")
    reg = pd.read_csv(out / "regimes.csv") if (out / "regimes.csv").exists() else pd.DataFrame()
    if not reg.empty:
        reg = reg.drop_duplicates(["task", "variant", "seed", "frac", "split", "regime"], keep="last")
    return runs, reg


def best_pinn(runs: pd.DataFrame) -> dict[str, str]:
    """Per task, the PINN weight with the lowest mean validation NRMSE."""
    v = runs[runs.variant.str.startswith("pinn@") & (runs.split == "val") & (runs.frac == 1.0)]
    return {t: str(g.groupby("variant")["nrmse"].mean().idxmin()) for t, g in v.groupby("task")}


def main_table(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per task, family and split: mean NRMSE, CI, seeds, gate.
    The PINN row is the validation-selected weight."""
    bp = best_pinn(runs)
    r = runs[runs.frac == 1.0].copy()
    keep = r.variant.isin(["physics", "nn", "residual", "gated"]) | (r.variant == r.task.map(bp))
    r = r[keep]
    rows = []
    for (task, fam, split), g in r.groupby(["task", "family", "split"]):
        m, h = mean_ci(g["nrmse"])
        rows.append(
            {
                "task": task,
                "family": fam,
                "variant": g.variant.iloc[0],
                "split": split,
                "nrmse": m,
                "ci": h,
                "seeds": g.seed.nunique(),
                "gate": g["gate_mean"].mean(),
            }
        )
    return pd.DataFrame(rows)


def ranks(tab: pd.DataFrame, split: str) -> pd.Series:
    t = tab[tab.split == split].pivot(index="task", columns="family", values="nrmse")
    return t.rank(axis=1).mean().reindex(ORDER)


def fmt_cell(m: float, h: float, best: bool) -> str:
    s = f"{m:.3f}" if m < 10 else f"{m:.1f}"
    if np.isfinite(h):
        s += f" ± {h:.3f}" if h < 10 else f" ± {h:.1f}"
    return f"**{s}**" if best else s


def leaderboard_md(tab: pd.DataFrame, task_order: list[str], split: str) -> str:
    t = tab[tab.split == split]
    head = "| task | " + " | ".join(FAMILY_LABEL[f] for f in ORDER) + " |"
    lines = [head, "|---" * (len(ORDER) + 1) + "|"]
    for task in task_order:
        g = t[t.task == task].set_index("family")
        if g.empty:
            continue
        best = g["nrmse"].idxmin()
        cells = [fmt_cell(g.at[f, "nrmse"], g.at[f, "ci"], f == best) if f in g.index else "–" for f in ORDER]
        lines.append(f"| `{task}` | " + " | ".join(cells) + " |")
    rk = ranks(tab, split)
    lines.append("| mean rank | " + " | ".join(f"{rk[f]:.2f}" for f in ORDER) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- figures
def fig_leaderboard(tab: pd.DataFrame, task_order: list[str], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(task_order) + 1.6), sharey=True)
    for ax, split, title in zip(
        axes, ("test", "ood"), ("in distribution", "out of distribution"), strict=True
    ):
        t = (
            tab[tab.split == split]
            .pivot(index="task", columns="family", values="nrmse")
            .reindex(task_order)[ORDER]
        )
        rel = t.div(t.min(axis=1), axis=0)
        im = ax.imshow(np.log10(rel.to_numpy()), cmap="RdYlGn_r", vmin=0, vmax=np.log10(4), aspect="auto")
        for i in range(rel.shape[0]):
            for j in range(rel.shape[1]):
                v = t.iat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}" if v < 10 else f"{v:.0f}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(ORDER)), [FAMILY_LABEL[f] for f in ORDER], rotation=30, ha="right")
        ax.set_yticks(range(len(task_order)), task_order)
        ax.set_title(f"test NRMSE, {title}")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_ticks(list(np.log10([1, 1.5, 2, 3, 4])), labels=["best", "1.5x", "2x", "3x", "≥4x"])
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _gate_series(task, preds: dict, split: str):
    """The series of `split` whose gate varies most, as a time-sorted frame."""
    data = task.load()
    idx = preds[f"{split}_idx"]
    meta = data.meta.iloc[idx].reset_index(drop=True)
    df = meta.assign(
        y=data.y[idx, 0],
        yhat=preds[f"{split}_y"][:, 0],
        phys=preds[f"{split}_physics"][:, 0],
        nn=preds[f"{split}_network"][:, 0],
        gate=preds[f"{split}_gate"][:, 0],
    )
    counts = df.groupby("series").size()
    ok = counts[counts >= 20].index
    if len(ok) == 0:
        return None
    sd = df[df.series.isin(ok)].groupby("series")["gate"].std()
    s = sd.idxmax()
    g = df[df.series == s].sort_values("time")
    if len(g) > 400:  # a readable window around the most varied stretch
        roll = g["gate"].rolling(100, center=True).std().fillna(0).to_numpy()
        c = int(np.argmax(roll))
        g = g.iloc[max(0, c - 200) : c + 200]
    return s, g


def fig_task(task, tab, reg, runs, out: Path, path: Path) -> None:
    name = task.name
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    # (a) NRMSE by family, test and OOD
    ax = axes[0, 0]
    t = tab[tab.task == name]
    for k, split in enumerate(("test", "ood")):
        g = t[t.split == split].set_index("family").reindex(ORDER)
        xs = np.arange(len(ORDER)) + (k - 0.5) * 0.38
        ax.bar(xs, g["nrmse"], 0.36, yerr=g["ci"].fillna(0), color=[COLORS[f] for f in ORDER],
               alpha=1.0 if split == "test" else 0.45, label=split, capsize=2)  # fmt: skip
    ax.set_xticks(range(len(ORDER)), [FAMILY_LABEL[f] for f in ORDER], rotation=20)
    ax.set_ylabel("NRMSE (solid: test, light: OOD)")
    ax.set_yscale("log")
    ax.set_title("error, mean and 95% CI over seeds")
    # (b) by regime, test split
    ax = axes[0, 1]
    if not reg.empty:
        bp = best_pinn(runs).get(name, "pinn@0.1")
        r = reg[(reg.task == name) & (reg.split == "test") & (reg.frac == 1.0)]
        r = r[r.variant.isin(["physics", "nn", "residual", "gated", bp])]
        piv = r.groupby(["regime", "variant"])["nrmse"].mean().unstack()
        piv = piv.rename(columns={bp: "pinn"}).reindex(columns=ORDER)
        regimes = list(piv.index)
        w = 0.8 / len(ORDER)
        for j, f in enumerate(ORDER):
            ax.bar(np.arange(len(regimes)) + (j - 2) * w, piv[f], w, color=COLORS[f], label=FAMILY_LABEL[f])
        gm = r[r.variant == "gated"].groupby("regime")["gate_mean"].mean().reindex(regimes)
        ax.set_xticks(range(len(regimes)), [f"{x}\ngate {gm[x]:.2f}" for x in regimes], fontsize=8)
        ax.set_yscale("log")
        ax.set_title("test NRMSE by regime (gate = weight on physics)")
        ax.legend(fontsize=7)
    # (c) gate over time
    ax = axes[1, 0]
    p = out / "preds" / f"{name}__gated.npz"
    shown = False
    if p.exists():
        z = dict(np.load(p))
        split = "ood" if "ood_gate" in z else "test"
        res = _gate_series(task, z, split)
        if res is not None:
            s, g = res
            for col, lab, c in (
                ("phys", "physics branch", "physics"),
                ("nn", "NN branch", "nn"),
                ("yhat", "gated", "gated"),
            ):
                ax.plot(
                    g["time"],
                    (g[col] - g["y"]).abs() + 1e-6,
                    color=COLORS[c],
                    lw=1.4 if c == "gated" else 0.9,
                    label=lab,
                )
            ax.set_yscale("log")
            ax.set_ylabel("absolute error")
            ax2 = ax.twinx()
            ax2.fill_between(g["time"], 0, g["gate"], color=COLORS["gated"], alpha=0.15, step="mid")
            ax2.set_ylim(0, 1)
            ax2.set_ylabel("gate (weight on physics)")
            ax.set_title(f"error of each branch and the gate, {split} series {s}")
            ax.set_xlabel("time")
            ax.legend(fontsize=7, loc="upper left")
            shown = True
    if not shown:
        ax.axis("off")
    # (d) data efficiency
    ax = axes[1, 1]
    bp = best_pinn(runs).get(name, "pinn@0.1")
    r = runs[(runs.task == name) & (runs.split == "test")]
    r = r[r.variant.isin(["physics", "nn", "residual", "gated", bp])]
    if r.frac.nunique() > 1:
        for v, g in r.groupby("variant"):
            fam = "pinn" if v.startswith("pinn") else v
            st = g.groupby("frac")["nrmse"].agg(["mean", "std", "count"])
            ax.errorbar(st.index, st["mean"], yerr=st["std"] / np.sqrt(st["count"]), color=COLORS[fam],
                        marker="o", ms=3, label=FAMILY_LABEL[fam], capsize=2)  # fmt: skip
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("fraction of training units")
        ax.set_ylabel("test NRMSE")
        ax.set_title("data efficiency (mean ± s.e.)")
        ax.legend(fontsize=7)
    else:
        ax.axis("off")
    fig.suptitle(f"{name}: {task.summary}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_ablations(runs: pd.DataFrame, task_order: list[str], path_gate: Path, path_pinn: Path) -> None:
    r = runs[(runs.frac == 1.0)]
    for variants, labels, path, title in (
        (["gated", "gated:x", "gated:preds", "gated:noaux", "gated:fixed"],
         ["learned gate", "gate on x only", "gate on branch outputs only", "no auxiliary loss", "fixed 0.5 blend"],
         path_gate, "gate ablation"),
        (["nn", "pinn@0.01", "pinn@0.1", "pinn@1", "pinn@10"],
         ["w = 0 (NN)", "w = 0.01", "w = 0.1", "w = 1", "w = 10"], path_pinn, "PINN weight"),
    ):  # fmt: skip
        fig, axes = plt.subplots(1, 2, figsize=(12, 0.4 * len(task_order) + 1.6), sharey=True)
        for ax, split in zip(axes, ("test", "ood"), strict=True):
            g = r[(r.split == split) & r.variant.isin(variants)]
            piv = (
                g.groupby(["task", "variant"])["nrmse"]
                .mean()
                .unstack()
                .reindex(index=task_order, columns=variants)
            )
            rel = piv.div(piv[variants[0]], axis=0)
            im = ax.imshow(np.log2(rel.to_numpy()), cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
            for i in range(rel.shape[0]):
                for j in range(rel.shape[1]):
                    v = rel.iat[i, j]
                    if np.isfinite(v):
                        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
            ax.set_xticks(range(len(variants)), labels, rotation=30, ha="right")
            ax.set_yticks(range(len(task_order)), task_order)
            ax.set_title(f"{title}: NRMSE relative to {labels[0]}, {split}")
        fig.colorbar(im, ax=axes, fraction=0.025, label="log2 ratio")
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------- page
def regime_md(reg: pd.DataFrame, runs: pd.DataFrame, task: str) -> str:
    bp = best_pinn(runs).get(task, "pinn@0.1")
    r = reg[
        (reg.task == task) & (reg.frac == 1.0) & reg.variant.isin(["physics", "nn", "residual", "gated", bp])
    ]
    if r.empty:
        return ""
    lines = [
        "| split | regime | share | " + " | ".join(FAMILY_LABEL[f] for f in ORDER) + " | gate |",
        "|---" * 9 + "|",
    ]
    for (split, regime), g in r.groupby(["split", "regime"]):
        nr = g.groupby("variant")["nrmse"].mean().rename({bp: "pinn"})
        n_tot = reg[
            (reg.task == task)
            & (reg.split == split)
            & (reg.variant == "gated")
            & (reg.seed == 0)
            & (reg.frac == 1.0)
        ]["n"].sum()
        n = g[(g.variant == "gated") & (g.seed == 0)]["n"].sum()
        best = nr.reindex(ORDER).idxmin()
        cells = [(f"**{nr[f]:.3f}**" if f == best else f"{nr[f]:.3f}") if f in nr else "–" for f in ORDER]
        gate = g[g.variant == "gated"]["gate_mean"].mean()
        lines.append(
            f"| {split} | {regime} | {n / max(n_tot, 1):.0%} | " + " | ".join(cells) + f" | {gate:.2f} |"
        )
    return "\n".join(lines)


def params_md(runs: pd.DataFrame, task_obj) -> str:
    truth = task_obj.true_parameters
    if not truth:
        return ""
    bp = best_pinn(runs).get(task_obj.name, "pinn@0.1")
    r = runs[(runs.task == task_obj.name) & (runs.split == "test") & (runs.frac == 1.0)]
    r = r[r.variant.isin(["physics", "residual", "gated", bp])]
    lines = [
        "| model | " + " | ".join(f"{k} (true {v:g})" for k, v in truth.items()) + " |",
        "|---" * (len(truth) + 1) + "|",
    ]
    for v, g in r.groupby("variant"):
        vals = pd.DataFrame([json.loads(s) for s in g["params"]])
        cells = []
        for k, true in truth.items():
            m, h = mean_ci(vals[k])
            cells.append(f"{m:.4f} ± {h:.4f} ({100 * (m - true) / true:+.1f} %)")
        fam = "pinn" if v.startswith("pinn") else v
        lines.append(f"| {FAMILY_LABEL[fam]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(out: Path, figures: Path, doc: Path) -> dict:
    from .. import tasks

    runs, reg = load(out)
    tab = main_table(runs)
    tab.to_csv(out / "leaderboard.csv", index=False)
    names = tasks.names()
    sim = [n for n in names if n in set(tab.task) and tasks.get(n).kind == "simulated"]
    real = [n for n in names if n in set(tab.task) and tasks.get(n).kind == "real"]
    order = sim + real
    figures.mkdir(parents=True, exist_ok=True)
    (figures / "tasks").mkdir(exist_ok=True)
    fig_leaderboard(tab, order, figures / "leaderboard.png")
    fig_ablations(runs, order, figures / "ablation_gate.png", figures / "ablation_pinn.png")
    for n in order:
        fig_task(tasks.get(n), tab, reg, runs, out, figures / "tasks" / f"{n}.png")

    bp = best_pinn(runs)

    def rel(p: Path) -> str:
        return os.path.relpath(p, doc.parent)

    parts = [
        "# Benchmark results",
        "",
        "<!-- Generated by `gatedphys report` from results/benchmark. Do not edit by hand. -->",
        "",
        "NRMSE is RMSE over the sd of the task's target (all samples), so splits and models of a task share one scale. "
        "Cells are the mean over seeds and the half-width of the 95 % t-interval. Bold is the lowest mean. "
        "The PINN column uses, per task, the physics weight with the lowest mean validation NRMSE among "
        + ", ".join(f"{w:g}" for w in (0.01, 0.1, 1, 10))
        + ". Seeds: "
        + ", ".join(str(s) for s in sorted(runs[runs.frac == 1.0].seed.unique()))
        + ".",
        "",
        f"![leaderboard]({rel(figures / 'leaderboard.png')})",
        "",
        "## In distribution (test split)",
        "",
        leaderboard_md(tab, order, "test"),
        "",
        "## Out of distribution",
        "",
        leaderboard_md(tab, order, "ood"),
        "",
        "PINN weight chosen per task: "
        + ", ".join(f"`{t}` {bp[t].split('@')[1]}" for t in order if t in bp)
        + ".",
        "",
        "## Ablations",
        "",
        f"![gate ablation]({rel(figures / 'ablation_gate.png')})",
        "",
        f"![PINN weight]({rel(figures / 'ablation_pinn.png')})",
        "",
        "## Tasks",
    ]
    for n in order:
        t = tasks.get(n)
        parts += [
            "",
            f"### `{n}`",
            "",
            f"{t.summary} Prior: {t.prior} It breaks: {t.breaks} OOD: {t.ood}",
            "",
            f"![{n}]({rel(figures / 'tasks' / f'{n}.png')})",
            "",
            "Error and gate by regime (mean over seeds; share = fraction of the split's samples):",
            "",
            regime_md(reg, runs, n),
        ]
        pm = params_md(runs, t)
        if pm:
            parts += [
                "",
                "Recovered physical parameters (mean ± 95 % CI over seeds, relative error):",
                "",
                pm,
            ]
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text("\n".join(parts) + "\n")
    return {"table": tab, "order": order}

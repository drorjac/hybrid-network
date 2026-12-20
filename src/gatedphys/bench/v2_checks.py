"""Mechanism checks of the V2 runs (DESIGN_V2 Section 9).

`ovb_table`: the parameter bias predicted by Proposition 1 of
`docs/theory_v2.md`, next to the measured bias, for `physics` on
`oscillator_inverse` and `heat_inverse` and for `symres:libminus` on the
oracle-library tasks. On the training rows, at the true parameters and
the true coefficients of the selected support (zero for terms outside the
truth), rho = true_map(x) - M(x), a = [T, Psi_A], and the predicted raw
bias is G_A^{-1} <a, rho> in standardised target units, mapped to natural
parameters to first order.

`diagnostics`: kappa per split and by distance to the training inputs,
the projection share, term selection frequencies, stage-A design summaries,
the input-noise-to-feature variance ratio of the selected terms on the ODE
tasks, and mixture weights on rows with kappa below 0.1 against w_bar.

    python -m gatedphys.bench.v2_checks results/v2_dev
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .. import tasks
from ..physics import ODEPhysics
from ..symbolic import Library, _problem, flatten_terms, make_symbolic
from .runner import ORACLE, Job, variant_spec

OVB_PHYSICS = ("oscillator_inverse", "heat_inverse")
ODE_NOISE = {
    "pendulum": (0.005, "abs"),
    "pendulum_drag": (0.005, "abs"),
    "pendulum_drag_inverse": (0.005, "abs"),
    "pendulum_magnet": (0.005, "abs"),
    "oscillator_inverse": (0.005, "abs"),
    "lotka_volterra": (0.01, "rel"),
}


def predicted_bias(task, support: list[str], library: Library | None) -> dict[str, float]:
    """Proposition 1 at the truth: {name: predicted bias}, physical
    parameters in natural units and library coefficients."""
    data = task.load()
    rows = data.splits["train"]
    units = data.meta["unit"].to_numpy()
    sp = make_symbolic(task.physics(), library)
    true_p = task.true_parameters
    names = sp.learnable_names()
    with torch.no_grad():
        for n in names:
            spec = sp.base._specs[n]
            v = true_p.get(n, sp.base.p(n).item())
            sp.base.raw[n].fill_(math.log(v) if spec.positive else v)
    sp.theta_init = {n: float(v.detach()) for n, v in sp.base.raw.items()}
    prob = _problem(sp, data.x, data.y, units, rows, library)
    flat = library.flat_names() if library is not None else []
    truth = flatten_terms(task.true_terms)
    cols = np.array([list(prob.E).index(flat.index(s)) for s in support if s in flat], int)
    xi = np.zeros(prob.nE)
    for j, c in enumerate(cols):
        xi[c] = truth.get(support[j], 0.0)
    m = task.true_map(data.x[rows])
    if m is None:
        return {}
    M = prob.predict(prob.theta0, xi)
    rho = ((m - M) / prob.y_sd).ravel()
    J = prob.jac(prob.theta0, xi, cols)
    G = J.T @ J / len(rho)
    b = np.linalg.pinv(G) @ (J.T @ rho / len(rho))
    out = {}
    for i, n in enumerate(names):
        spec = sp.base._specs[n]
        val = sp.base.p(n).item()
        out[n] = float(b[i] * val if spec.positive else b[i])
    for j, s in enumerate(support):
        if s in flat:
            out[s] = float(b[len(names) + j])
    return out


def ovb_table(out: Path) -> pd.DataFrame:
    """Predicted and measured biases per dataset; written to checks/ovb.csv."""
    df = pd.read_csv(out / "runs.csv").drop_duplicates(["key", "split"], keep="last")
    df = df[(df.split == "test") & (df.frac == 1.0)]
    if "failed" in df:
        df = df[df.failed.fillna(0) == 0]
    rows = []
    jobs = [(t, "physics") for t in OVB_PHYSICS] + [(t, "symres:libminus") for t in ORACLE]
    for t, v in jobs:
        g = df[(df.task == t) & (df.variant == v)]
        for r in g.itertuples():
            ds = int(getattr(r, "data_seed", 0) or 0)
            task = tasks.get(t, data_seed=ds)
            if v == "physics":
                lib, support, found = None, [], {}
            else:
                lib = task.library()
                assert lib is not None
                lib = lib.without(set(flatten_terms(task.true_terms)))
                sym = json.loads(r.symbolic) if isinstance(r.symbolic, str) else {}
                support = list(sym.get("support", []))
                found = flatten_terms(sym.get("terms", {}))
            pred = predicted_bias(task, support, lib)
            params = json.loads(r.params) if isinstance(r.params, str) else {}
            for name, pb in pred.items():
                if name in task.true_parameters:
                    meas = params.get(name, math.nan) - task.true_parameters[name]
                else:
                    meas = found.get(name, 0.0) - flatten_terms(task.true_terms).get(name, 0.0)
                rows.append(
                    {
                        "task": t,
                        "variant": v,
                        "seed": r.seed,
                        "data_seed": ds,
                        "name": name,
                        "predicted": pb,
                        "measured": meas,
                    }
                )
    tab = pd.DataFrame(rows)
    (out / "checks").mkdir(exist_ok=True)
    tab.to_csv(out / "checks" / "ovb.csv", index=False)
    return tab


def noise_ratio(task_name: str, support: list[str], n_mc: int = 20, seed: int = 0) -> dict[str, float]:
    """var(phi(s + e) - phi(s)) / var(phi(s)) for each selected RHS term,
    with the task's state noise e, on the training rows at tau = 0."""
    if task_name not in ODE_NOISE:
        return {}
    task = tasks.get(task_name)
    lib = task.library()
    phys = task.physics()
    if lib is None or lib.placement != "rhs" or not isinstance(phys, ODEPhysics):
        return {}
    data = task.load()
    x = torch.as_tensor(data.x[data.splits["train"]], dtype=torch.float64)
    s = x[:, phys.state_cols]
    p = {k: v.double() for k, v in phys.params().items()}
    sd, kind = ODE_NOISE[task_name]
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for name in support:
        f = lib.names.index(name.split(":", 1)[1])
        base = lib(s, x, 0.0, p, [f])[:, 0]
        diffs = []
        for _ in range(n_mc):
            e = torch.randn(s.shape, generator=gen, dtype=torch.float64) * sd
            sn = s + (e * s if kind == "rel" else e)
            diffs.append(lib(sn, x, 0.0, p, [f])[:, 0] - base)
        out[name] = float(torch.stack(diffs).var() / base.var().clamp_min(1e-300))
    return out


def parse_pred_name(stem: str) -> tuple[str, str, int] | None:
    """(task, variant, data_seed) from a predictions file name
    `<task>__<variant>[__d<data_seed>]`."""
    parts = stem.split("__")
    if len(parts) == 2:
        return parts[0], parts[1], 0
    if len(parts) == 3 and parts[2].startswith("d") and parts[2][1:].isdigit():
        return parts[0], parts[1], int(parts[2][1:])
    return None


def rebuild_kernel(task_name: str, variant: str, data_seed: int, model_seed: int):
    """The support kernel of a fit, rebuilt as in `prefit`: the dataset of
    `data_seed`, the model's input scaling and the kernel seed `model_seed`.
    Returns (task, kernel, x_mu, x_sd), or None for a variant without one."""
    from ..training import build_model

    task = tasks.get(task_name, data_seed=data_seed)
    data = task.load()
    family, cfg = variant_spec(variant)
    model = build_model(family, task, cfg, seed=model_seed)
    if not hasattr(model, "_fit_kernel"):
        return None
    tr = data.splits["train"]
    model.set_scales(torch.as_tensor(data.x[tr]), torch.as_tensor(data.y[tr]))
    model._fit_kernel(data, model_seed)  # type: ignore[operator]
    return task, model.kernel, model.x_mu.numpy(), model.x_sd.numpy()


def diagnostics(out: Path) -> dict[str, pd.DataFrame]:
    """Mechanism summaries, written to `out/checks/*.csv`."""
    df = pd.read_csv(out / "runs.csv").drop_duplicates(["key", "split"], keep="last")
    df = df[(df.frac == 1.0) & df.family.isin(["symres", "mixture"])]
    if "failed" in df:
        df = df[df.failed.fillna(0) == 0]
    res: dict[str, pd.DataFrame] = {}
    res["kappa_split"] = df.groupby(["task", "variant", "split"])["support_mean"].describe().reset_index()
    te = df[df.split == "test"]
    design, terms, noise = [], [], []
    for r in te.itertuples():
        sym = json.loads(r.symbolic) if isinstance(r.symbolic, str) else {}
        design.append(
            {
                "task": r.task,
                "variant": r.variant,
                "seed": r.seed,
                "data_seed": getattr(r, "data_seed", 0),
                "n_units": sym.get("n_units"),
                "cond": sym.get("cond"),
                "rank_T": sym.get("rank_T"),
                "projection_share": sym.get("projection_share"),
                "alpha": sym.get("alpha"),
                "alpha_fallback": sym.get("alpha_fallback"),
            }
        )
        for s in sym.get("support", []):
            terms.append({"task": r.task, "variant": r.variant, "term": s})
    res["design"] = pd.DataFrame(design)
    if terms:
        t = pd.DataFrame(terms)
        n = te.groupby(["task", "variant"]).size().rename("fits")
        res["terms"] = (
            t.groupby(["task", "variant", "term"])
            .size()
            .rename("selected")
            .reset_index()
            .join(n, on=["task", "variant"])
        )
        for (task, _v), g in t[t.variant == "symres"].groupby(["task", "variant"]):
            for name, ratio in noise_ratio(task, sorted(set(g.term))).items():
                noise.append({"task": task, "term": name, "noise_to_feature_var": ratio})
    res["noise_ratio"] = pd.DataFrame(noise)
    # kappa by distance bin and mixture weights where kappa < 0.1, from the
    # saved predictions; each file is joined to its run by the full job key
    bins, weights = [], []
    for npz in sorted((out / "preds").glob("*__*.npz")):
        parsed = parse_pred_name(npz.stem)
        if parsed is None:
            continue
        task_name, variant, ds = parsed
        if not variant.startswith(("symres", "mixture")):
            continue
        z = np.load(npz)
        key = Job(task_name, variant, 0, 1.0, ds).key
        run = df[(df.key == key) & (df.split == "test")]
        if run.empty or "ood_support" not in z:
            continue
        r0 = run.iloc[-1]
        ms = r0.get("model_seed", math.nan)
        kern = rebuild_kernel(task_name, variant, ds, int(ms) if pd.notna(ms) else int(r0.seed))
        if kern is None:
            continue
        task, kernel, mu, sd = kern
        data = task.load()
        for split in ("test", "ood"):
            if f"{split}_support" not in z:
                continue
            d = kernel.distance((data.x[z[f"{split}_idx"]] - mu) / sd) / kernel.radius
            cut = pd.cut(d, [0, 1, 1.5, 2, 3, np.inf], right=False)
            kap = z[f"{split}_support"][:, 0]
            for b, g in pd.Series(kap).groupby(cut, observed=True):
                bins.append(
                    {
                        "task": task_name,
                        "variant": variant,
                        "data_seed": ds,
                        "split": split,
                        "distance_bin": str(b),
                        "n": len(g),
                        "kappa_mean": float(g.mean()),
                    }
                )
        if variant.startswith("mixture") and "ood_weights" in z:
            sym = json.loads(r0.symbolic) if isinstance(r0.symbolic, str) else {}
            low = z["ood_support"][:, 0] < 0.1
            wb = list(sym.get("w_bar", {}).values())
            if low.any() and wb:
                w = z["ood_weights"][low].mean(0)[: len(wb)]
                weights.append(
                    {
                        "task": task_name,
                        "variant": variant,
                        "data_seed": ds,
                        "n_low": int(low.sum()),
                        "weights_low_kappa": json.dumps([round(float(v), 4) for v in w]),
                        "w_bar": json.dumps([round(float(v), 4) for v in wb]),
                        "l1": float(np.abs(w - np.asarray(wb)).sum()),
                    }
                )
    res["kappa_distance"] = pd.DataFrame(bins)
    res["mixture_low_kappa"] = pd.DataFrame(weights)
    (out / "checks").mkdir(exist_ok=True)
    for name, tab in res.items():
        tab.to_csv(out / "checks" / f"{name}.csv", index=False)
    return res


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    out = Path(args[0] if args else "results/v2_dev")
    ovb_table(out)
    diagnostics(out)
    print(f"checks written to {out / 'checks'}")


if __name__ == "__main__":
    main()

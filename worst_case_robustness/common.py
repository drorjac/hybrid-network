"""Shared pieces of the worst-case analysis of the cml_openmrg task (rain from OpenMRG links).

The models are gatedphys' own families, built with gp.build_model and trained with gp.fit (the project's loop,
early stopping on validation). Defenses use the same loop through the model's extra_loss hook, so defended and
undefended models differ only in that one term.

Attack surface: the 30 attenuation lags (att_t-29 ... att_t-0, dB) of a row. Link metadata (frequency, length,
k, alpha, tau) is fixed: the attacker does not change the link, only what it reports.
Goal: hide rain. A target row is one the clean model puts at >= RAIN mm/h; it is missed when the attacked
prediction falls below RAIN.
"""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import gatedphys as gp  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)
TASK = "cml_openmrg"
H = 30                      # attenuation lags, columns 0..29
RAIN = 2.0                  # mm/h; the task's own regime boundary (light rain and dry below 2)
Q = 0.1                     # dB, assumed reporting resolution of attenuation
FAMILIES = ["physics", "nn", "residual", "gated", "pinn"]
torch.set_num_threads(4)


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def save(name, obj):
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(RESULTS / f"{name}.csv", index=False)
    else:
        (RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))


def task():
    return gp.tasks.get(TASK)


def data():
    return task().load()


def att_bounds(d):
    a = d.part("train")[0][:, :H]
    return float(a.min()), float(a.max())


# ---------------------------------------------------------------- models and defenses
class _Defended:
    """Mixin: adds, to every training minibatch, the loss on a perturbed copy of the rows (the project's
    extra_loss hook). kind 'noise': uniform noise in [-eps, eps] dB on the lags; 'adv': PGD-3 on the lags."""

    def extra_loss(self, x, out, idx):
        y = self._ytr[idx]
        d = torch.zeros_like(x[:, :H])
        if self._kind == "noise":
            d = (torch.rand_like(d) * 2 - 1) * self._eps
        else:
            d = (torch.rand_like(d) * 2 - 1) * self._eps
            for _ in range(3):
                d.requires_grad_(True)
                xa = torch.cat([x[:, :H] + d, x[:, H:]], 1)
                l = (((self.predict(xa) - y) / self.y_sd) ** 2).mean()
                g, = torch.autograd.grad(l, d)
                d = (d.detach() + 0.5 * self._eps * g.sign()).clamp(-self._eps, self._eps)
        xa = torch.cat([x[:, :H] + d.detach(), x[:, H:]], 1)
        return (((self.predict(xa) - y) / self.y_sd) ** 2).mean()


def build(family, seed, defense=None, eps=1.0, d=None):
    t = task()
    m = gp.build_model(family, t, seed=seed)
    if defense:
        d = d or t.load()
        m.__class__ = type(f"Defended{type(m).__name__}", (_Defended, type(m)), {})
        m._kind, m._eps = defense, eps
        m._ytr = torch.as_tensor(d.part("train")[1], dtype=torch.float32)
    return m


def fit(family, seed, defense=None, eps=1.0, d=None, max_epochs=200):
    t = task()
    d = d or t.load()
    m = build(family, seed, defense, eps, d)
    r = gp.fit(m, t, gp.TrainConfig(seed=seed, max_epochs=max_epochs), data=d)
    m.eval()
    return m, r


class Ensemble(torch.nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = torch.nn.ModuleList(models)

    def forward(self, x):
        return torch.stack([m.predict(x) for m in self.models]).mean(0)

    def std(self, x):
        return torch.stack([m.predict(x) for m in self.models]).std(0, correction=0)


def out(model, x):
    """Rain prediction (n, 1) of an ensemble, a gatedphys model (its Prediction.y) or a plain callable."""
    o = model(x)
    return o.y if hasattr(o, "y") else o


def predict(model, x, batch=8192):
    with torch.no_grad():
        return np.concatenate([out(model, torch.as_tensor(x[i:i + batch], dtype=torch.float32)).numpy()
                               for i in range(0, len(x), batch)])[:, 0]


# ---------------------------------------------------------------- attack
def finish(x0, d, eps, physical, lo, hi, quantize=True):
    """Project a lag perturbation d onto the threat model. PGD steps are smaller than the 0.1 dB grid, so the
    iterations project without rounding and only the final perturbation is put on the grid."""
    d = d.clamp(-eps, eps)
    if physical:
        # change between consecutive 10-min lags of the perturbation at most eps / 2: a slow drift, not a spike
        for j in range(1, H):
            d[:, j] = torch.maximum(torch.minimum(d[:, j], d[:, j - 1] + eps / 2), d[:, j - 1] - eps / 2)
        a = (x0[:, :H] + d).clamp(lo, hi)
        if quantize:
            a = torch.round(a / Q) * Q
        a = torch.minimum(torch.maximum(a, x0[:, :H] - eps), x0[:, :H] + eps)   # rounding may step past eps
        d = a - x0[:, :H]
    return d


def attack(model, x, eps, kind="pgd", physical=False, steps=20, restarts=1, lo=-1e9, hi=1e9, seed=0, grad_model=None):
    """Lower the predicted rain of rows x by changing their lags within an L-inf ball of eps dB.
    kind: random (uniform noise of the same size), fgsm, pgd. grad_model: craft on another model (transfer)."""
    g_m = grad_model or model
    x0 = torch.as_tensor(x, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    if kind == "random":
        d = (torch.rand(x0.shape[0], H, generator=gen) * 2 - 1) * eps
        d = finish(x0, d, eps, physical, lo, hi)
        return torch.cat([x0[:, :H] + d, x0[:, H:]], 1).numpy()
    best, best_y = x0.clone(), predict(model, x)
    n_steps = 1 if kind == "fgsm" else steps
    alpha = eps if kind == "fgsm" else 2.5 * eps / steps
    for r in range(restarts):
        d = torch.zeros(x0.shape[0], H) if r == 0 else (torch.rand(x0.shape[0], H, generator=gen) * 2 - 1) * eps
        for _ in range(n_steps):
            d.requires_grad_(True)
            y = out(g_m, torch.cat([x0[:, :H] + d, x0[:, H:]], 1)).sum()
            g, = torch.autograd.grad(y, d)
            d = finish(x0, d.detach() - alpha * g.sign(), eps, physical, lo, hi, quantize=False)
        d = finish(x0, d, eps, physical, lo, hi)
        xa = torch.cat([x0[:, :H] + d, x0[:, H:]], 1)
        ya = predict(model, xa.numpy())
        better = ya < best_y
        best[better], best_y[better] = xa[better], ya[better]
    return best.numpy()


def scores(model, x, xa):
    p0, p1 = predict(model, x), predict(model, xa)
    t = p0 >= RAIN
    return dict(n_rain=int(t.sum()), rain_before=float(p0[t].mean()), rain_after=float(p1[t].mean()),
                drop_pct=float(100 * (1 - p1[t].mean() / p0[t].mean())), missed=float((p1[t] < RAIN).mean()))


def with_y(d, x=None, y=None, train=None):
    """A copy of the task data with other training inputs / targets (the val/test/ood splits untouched)."""
    x = d.x if x is None else x
    y = d.y if y is None else y
    splits = dict(d.splits)
    if train is not None:
        splits["train"] = train
    return replace(d, x=x, y=y, splits=splits)

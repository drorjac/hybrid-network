"""Three-branch rain hybrids across regions: power law (PL), wet-antenna
law (WA) and a network, blended by a gate.

Exploratory, not covered by the v2 protocol. Datasets: OpenMRG
(Gothenburg, gauges), OpenRainER (Emilia-Romagna, gauge-adjusted radar),
OpenMesh (New York, gauges), and the simulated `rain_sensor` task.

Branches, on the attenuation A of the last m minutes of the window:
  PL: R = mean(((A - tau)_+ / (k L))^(1 / alpha))      (ITU-R P.838-3 inverse)
  WA: R = mean(((A - tau - A_w)_+ / (k L))^(1 / alpha)), A_w >= 0 learned
  NN: an MLP on the standardised window and link features.
Gates (softmax over the three branches):
  mlp:    MLP of the inputs and the branch outputs
  preds:  MLP of the branch outputs only
  gru:    GRU over the attenuation window, plus link features and outputs
  global: three learned constants (no input dependence)
Baselines: PL alone, WA alone (A_w fitted), NN alone.

Experiments:
  sim:    rain_sensor, its own splits (test and OOD).
  lodo:   train on two datasets, test on the third (all its links and days).
  pooled: train on all three, balanced, test on each dataset's test split
          (new days, seen links) and OOD split (unseen links).
Every dataset is capped at the same number of training samples.

    OMP_NUM_THREADS=1 python examples/cml_cross_region.py --seeds 3
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

REAL = {"openmrg": "cml_openmrg", "openrainer": "cml_openrainer", "openmesh": "cml_openmesh"}
N_TRAIN, N_VAL, N_TEST = 20_000, 4_000, 10_000
MODELS = ("PL", "WA", "NN", "gate:mlp", "gate:preds", "gate:gru", "gate:global")
WET, HEAVY = 0.1, 2.0


# -- data ---------------------------------------------------------------
def _arrays(task_name: str) -> dict:
    """Window, link features, bin length and target of every sample, with
    the task's splits. CML: 30-min window, bin m from the dataset.
    rain_sensor: 15-min window, 5-min bin, no dead zone."""
    from gatedphys import tasks

    t = tasks.get(task_name)
    d = t.load()
    if task_name == "rain_sensor":
        W, m = 15, 5
        stat = np.hstack([d.x[:, W : W + 4], np.zeros((len(d.x), 1), np.float32)])
    else:
        W, m = 30, int(t.m)
        stat = d.x[:, W : W + 5]
    return {
        "att": d.x[:, :W].astype(np.float32),
        "stat": stat.astype(np.float32),  # freq, L, k, alpha, tau
        "m": np.full(len(d.x), m, np.float32),
        "y": d.y[:, 0].astype(np.float32),
        "splits": d.splits,
    }


def _take(a: dict, idx: np.ndarray) -> dict:
    return {k: a[k][idx] for k in ("att", "stat", "m", "y")}


def _cat(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in ("att", "stat", "m", "y")}


def _cap(idx: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    return idx if len(idx) <= n else np.sort(rng.choice(idx, n, replace=False))


# -- model --------------------------------------------------------------
class Branches(nn.Module):
    """PL and WA on a window whose last m minutes form the bin."""

    def __init__(self, W: int):
        super().__init__()
        self.W = W
        self.log_aw = nn.Parameter(torch.tensor(np.log(0.5), dtype=torch.float32))

    def forward(self, att, stat, m):
        L, k, alpha, tau = stat[:, 1:2], stat[:, 2:3], stat[:, 3:4], stat[:, 4:5]
        pos = torch.arange(self.W, dtype=att.dtype)[None, :]
        mask = (pos >= self.W - m[:, None]).to(att.dtype)

        def law(a):
            eps = 1e-6
            r = (torch.relu(a) / (k * L) + eps) ** (1 / alpha) - eps ** (1 / alpha)
            return (r * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True)

        pl = law(att - tau)
        wa = law(att - tau - self.log_aw.exp())
        return pl, wa


def mlp(i: int, o: int, h: int = 64) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))


class Hybrid(nn.Module):
    def __init__(self, kind: str, W: int, scales: dict):
        super().__init__()
        self.kind, self.W = kind, W
        for n, v in scales.items():
            self.register_buffer(n, torch.as_tensor(v, dtype=torch.float32))
        self.br = Branches(W)
        d_in = W + 6  # window, 5 link features, m
        self.net = mlp(d_in, 1) if kind in ("NN",) or kind.startswith("gate") else None
        g = kind.split(":")[1] if kind.startswith("gate") else ""
        if g == "mlp":
            self.gate = mlp(d_in + 3, 3, 32)
        elif g == "preds":
            self.gate = mlp(3, 3, 32)
        elif g == "gru":
            self.gru = nn.GRU(1, 16, batch_first=True)
            self.gate = mlp(16 + 6 + 3, 3, 32)
        elif g == "global":
            self.logits = nn.Parameter(torch.zeros(3))

    def _x(self, att, stat, m):
        a = (att - self.a_mu) / self.a_sd
        s = (torch.cat([stat, m[:, None]], 1) - self.s_mu) / self.s_sd
        return a, s

    def forward(self, att, stat, m):
        pl, wa = self.br(att, stat, m)
        if self.kind == "PL":
            return pl, None
        if self.kind == "WA":
            return wa, None
        a, s = self._x(att, stat, m)
        nn_out = self.net(torch.cat([a, s], 1)) * self.y_sd + self.y_mu
        if self.kind == "NN":
            return nn_out, None
        B = torch.cat([pl, wa, nn_out], 1)
        Bs = (B - self.y_mu) / self.y_sd
        g = self.kind.split(":")[1]
        if g == "global":
            logit = self.logits.expand(len(B), 3)
        elif g == "mlp":
            logit = self.gate(torch.cat([a, s, Bs.clamp(-10, 10)], 1))
        elif g == "preds":
            logit = self.gate(Bs.clamp(-10, 10))
        else:
            _, h = self.gru(a[:, :, None])
            logit = self.gate(torch.cat([h[0], s, Bs.clamp(-10, 10)], 1))
        w = torch.softmax(logit, 1)
        return (w * B).sum(1, keepdim=True), w


# -- training -----------------------------------------------------------
def _t(d: dict):
    return (
        torch.as_tensor(d["att"]),
        torch.as_tensor(d["stat"]),
        torch.as_tensor(d["m"]),
        torch.as_tensor(d["y"]),
    )


def fit(kind: str, tr: dict, va: dict, seed: int, epochs: int = 30, steps: int = 100, patience: int = 5):
    torch.manual_seed(seed)
    np.random.seed(seed)
    W = tr["att"].shape[1]
    sm = np.hstack([tr["stat"], tr["m"][:, None]])
    scales = {
        "a_mu": tr["att"].mean(),
        "a_sd": tr["att"].std() + 1e-6,
        "s_mu": sm.mean(0),
        "s_sd": sm.std(0) + 1e-6,
        "y_mu": tr["y"].mean(),
        "y_sd": tr["y"].std() + 1e-6,
    }
    model = Hybrid(kind, W, scales)
    params = [p for p in model.parameters() if p.requires_grad]
    if kind == "PL":
        return model, 0
    opt = torch.optim.Adam(params, lr=3e-3)
    T, V = _t(tr), _t(va)
    ysd = float(scales["y_sd"])
    best, best_state, bad, done = np.inf, None, 0, 0
    rng = np.random.default_rng(seed)
    for _ep in range(epochs):
        done += 1
        model.train()
        for _ in range(steps):
            i = torch.as_tensor(rng.integers(0, len(T[3]), 512))
            out, _ = model(T[0][i], T[1][i], T[2][i])
            loss = (((out[:, 0] - T[3][i]) / ysd) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float((((model(*V[:3])[0][:, 0] - V[3]) / ysd) ** 2).mean())
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: x.clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, done


def score(model: Hybrid, d: dict) -> dict:
    with torch.no_grad():
        out, w = model(*_t(d)[:3])
    p, y = out[:, 0].numpy().astype(float), d["y"].astype(float)
    e = p - y
    wet, heavy = y >= WET, y >= HEAVY
    r = {
        "n": len(y),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "nrmse": float(np.sqrt(np.mean(e**2)) / (y.std() + 1e-9)),
        "bias": float(e.mean()),
        "corr": float(np.corrcoef(p, y)[0, 1]) if p.std() > 0 else float("nan"),
        "rmse_wet": float(np.sqrt(np.mean(e[wet] ** 2))) if wet.any() else float("nan"),
        "rmse_heavy": float(np.sqrt(np.mean(e[heavy] ** 2))) if heavy.any() else float("nan"),
        "a_w": float(model.br.log_aw.detach().exp()),
    }
    if w is not None:
        wm = w.numpy().mean(0)
        r.update({"w_PL": float(wm[0]), "w_WA": float(wm[1]), "w_NN": float(wm[2])})
        if heavy.any():
            r["w_NN_heavy"] = float(w.numpy()[heavy, 2].mean())
    return r


# -- experiments --------------------------------------------------------
def build_experiments(seed_data: int = 0) -> list[tuple[str, str, dict, dict, dict[str, dict]]]:
    """(experiment, fold, train, val, {eval name: data})."""
    rng = np.random.default_rng(seed_data)
    ex = []
    s = _arrays("rain_sensor")
    sp = s["splits"]
    ex.append(
        (
            "sim",
            "rain_sensor",
            _take(s, _cap(sp["train"], N_TRAIN, rng)),
            _take(s, _cap(sp["val"], N_VAL, rng)),
            {"test": _take(s, _cap(sp["test"], N_TEST, rng)), "ood": _take(s, _cap(sp["ood"], N_TEST, rng))},
        )
    )
    R = {k: _arrays(v) for k, v in REAL.items()}
    tr = {k: _take(a, _cap(a["splits"]["train"], N_TRAIN, rng)) for k, a in R.items()}
    va = {k: _take(a, _cap(a["splits"]["val"], N_VAL, rng)) for k, a in R.items()}
    allidx = {k: _cap(np.arange(len(a["y"])), 2 * N_TEST, rng) for k, a in R.items()}
    for held in R:
        rest = [k for k in R if k != held]
        ex.append(
            (
                "lodo",
                f"test={held}",
                _cat([tr[k] for k in rest]),
                _cat([va[k] for k in rest]),
                {held: _take(R[held], allidx[held])},
            )
        )
    ev = {}
    for k, a in R.items():
        ev[f"{k}/test"] = _take(a, _cap(a["splits"]["test"], N_TEST, rng))
        ev[f"{k}/ood"] = _take(a, _cap(a["splits"]["ood"], N_TEST, rng))
    ex.append(("pooled", "all3", _cat(list(tr.values())), _cat(list(va.values())), ev))
    return ex


_EX: list = []


def _init(ex):
    global _EX
    torch.set_num_threads(1)
    _EX = ex


def job(i: int, kind: str, seed: int) -> list[dict]:
    name, fold, tr, va, evs = _EX[i]
    t0 = time.time()
    model, ep = fit(kind, tr, va, seed)
    sec = time.time() - t0
    rows = []
    for en, d in evs.items():
        rows.append(
            {
                "experiment": name,
                "fold": fold,
                "eval": en,
                "model": kind,
                "seed": seed,
                "epochs": ep,
                "seconds": round(sec, 1),
                "n_train": len(tr["y"]),
                **score(model, d),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--out", default="results/cml_cross")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ex = build_experiments()
    print(f"data ready in {time.time() - t0:.0f}s:", [(e[0], e[1], len(e[2]["y"])) for e in ex], flush=True)
    jobs = [
        (i, k, s) for i in range(len(ex)) for k in MODELS for s in range(a.seeds) if not (k == "PL" and s > 0)
    ]
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(ex,)) as pool:
        futs = [pool.submit(job, *j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            rows += f.result()
            if n % 10 == 0 or n == len(futs):
                print(f"[{n}/{len(futs)}] {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False)
    (out / "meta.json").write_text(
        json.dumps(
            {
                "n_train_cap": N_TRAIN,
                "n_val_cap": N_VAL,
                "n_test_cap": N_TEST,
                "seeds": a.seeds,
                "models": MODELS,
                "minutes": round((time.time() - t0) / 60, 1),
            },
            indent=1,
        )
    )
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()

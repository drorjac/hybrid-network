"""Rain from real commercial microwave links (CML): OpenMesh and OpenMRG.

The link archives are reduced to a common format (links.csv,
series.parquet, reference.parquet, meta.json) by the study in
`examples/cml_icassp`; these tasks read that output from
`$CML_DATA_ROOT/<dataset>/derived/hybrid`.

A sample is one bin of one link (15 min on OpenMesh, 10 min on OpenMRG).
Input: the excess attenuation over a causal 24-h rolling median for the 30
minutes ending with the bin, then the link's frequency, length, ITU k and
alpha, and a dead zone tau of three robust noise sd (estimated without
labels). Target: the reference rain rate over the bin (gauges near the
link), mm/h.

Prior: the inverse ITU-R P.838-3 power law, minute by minute over the bin,
R = mean((max(x - tau, 0) / (k L))^(1 / alpha)).

The prior holds in heavy rain (R >= 2 mm/h) and breaks in light rain and
dry weather, where wet antennas, baseline wander and the dead zone matter.
ID splits are days of the training links (70/15/15, the same for every
model). The OOD split is a quarter of the links, held out entirely.
Dry bins are subsampled to a quarter to keep the task laptop-sized.
"""

from __future__ import annotations

import json
from typing import ClassVar

import numpy as np
import pandas as pd
import torch

from ..data import TaskData, split_by_unit
from ..datasets import cache_dir, cml_root
from ..physics import CallablePhysics, PhysicalParameter, Physics
from ..symbolic import Library
from ._links import link_library, make_inverse_law
from .base import Predictor, Task, register
from .itu import k_alpha

HISTORY = 30
WET = 0.1


def robust_sd(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else float("nan")


def build_samples(
    root, history: int = HISTORY, dry_keep: float = 0.25, seed: int = 0
) -> dict[str, np.ndarray]:
    links = pd.read_csv(root / "links.csv", dtype={"link_id": str})
    series = pd.read_parquet(root / "series.parquet")
    ref = pd.read_parquet(root / "reference.parquet")
    meta = json.loads((root / "meta.json").read_text())
    bin_min = max(10, int(meta["ref_minutes"]))
    m = bin_min
    rng = np.random.default_rng(seed)
    sgrp = dict(tuple(series.groupby("link_id", sort=False)))
    rgrp = dict(tuple(ref.groupby("link_id", sort=False)))
    X, Y, L, T = [], [], [], []
    for li, row in links.iterrows():
        lid = row["link_id"]
        if lid not in sgrp or lid not in rgrp:
            continue
        s = sgrp[lid].set_index("time")["attn_db"].sort_index()
        s = s[~s.index.duplicated()].resample("1min").mean()
        s = s.interpolate(limit=5, limit_area="inside")
        base = s.rolling("24h", min_periods=60).median()
        x = (s - base).to_numpy(float)
        tau = max(3 * robust_sd(np.diff(x)) / np.sqrt(2), float(row.get("quant_db", 0) or 0), 0.05)
        r = rgrp[lid].set_index("time")["rain_mmh"].sort_index()
        rb = r[~r.index.duplicated()].resample(f"{bin_min}min").mean()
        t0 = s.index[0]
        bins = rb.index[rb.index >= t0 + pd.Timedelta(minutes=history - bin_min)]
        i_end = np.asarray(((bins - t0) / pd.Timedelta(minutes=1)).astype(int) + m)
        ok = i_end <= len(x)
        bins, i_end = bins[ok], i_end[ok]
        if len(bins) == 0:
            continue
        win = np.lib.stride_tricks.sliding_window_view(x, history)[i_end - history]
        tgt = rb.loc[bins].to_numpy(float)
        keep = (np.isnan(win).mean(1) <= 0.2) & np.isfinite(tgt)
        keep &= (tgt >= WET) | (rng.random(len(tgt)) < dry_keep)
        win = np.nan_to_num(win[keep], nan=0.0)
        k, a = (float(v) for v in k_alpha(row["freq_ghz"], row["pol"]))
        feats = np.tile([row["freq_ghz"], row["length_km"], k, a, tau], (len(win), 1))
        X.append(np.hstack([win, feats]).astype(np.float32))
        Y.append(tgt[keep].astype(np.float32))
        L.append(np.full(len(win), li))
        T.append(np.asarray(bins[keep], dtype="datetime64[m]").astype(np.int64))
    return {
        "x": np.vstack(X),
        "y": np.concatenate(Y),
        "link": np.concatenate(L),
        "t": np.concatenate(T),
        "m": np.array(m),
    }


class CMLTask(Task):
    kind = "real"
    dataset: ClassVar[str] = ""
    prior = "Inverse ITU-R P.838-3 power law with a noise dead zone."
    breaks = "Light rain and dry bins (R < 2 mm/h): wet antennas, baseline wander, dead zone."
    ood = "A quarter of the links, never seen in training."

    @property
    def root(self):
        return cml_root() / self.dataset / "derived" / "hybrid"

    def available(self) -> bool:
        return (self.root / "series.parquet").exists()

    def build(self) -> TaskData:
        cache = cache_dir() / f"cml_{self.dataset}.npz"
        if cache.exists():
            z = dict(np.load(cache))
        else:
            z = build_samples(self.root)
            np.savez(cache, **z)  # type: ignore[arg-type]
        x, y, link, tmin = z["x"], z["y"], z["link"], z["t"]
        self.m = int(z["m"])
        day = tmin // 1440
        rng = np.random.default_rng(0)
        ulinks = np.unique(link)
        ood_links = rng.choice(ulinks, max(1, len(ulinks) // 4), replace=False)
        is_ood = np.isin(link, ood_links)
        meta = pd.DataFrame(
            {
                "unit": day,
                "series": link,
                "time": tmin / 60.0,
                "regime": np.select(
                    [y >= 2.0, y >= WET],
                    ["prior holds (heavy rain)", "prior breaks (light rain)"],
                    "prior breaks (dry)",
                ),
            }
        )
        idx_id = np.flatnonzero(~is_ood)
        sp = split_by_unit(day[idx_id], seed=0)
        splits = {k: idx_id[v] for k, v in sp.items()}
        splits["ood"] = np.flatnonzero(is_ood)
        names = [f"att_t-{HISTORY - 1 - i}" for i in range(HISTORY)] + [
            "freq_ghz",
            "length_km",
            "k",
            "alpha",
            "tau",
        ]
        return TaskData(x, y, splits, meta, names, ["rain_mmh"])

    def physics(self) -> Physics:
        if not hasattr(self, "m"):
            self.load()
        m, H = self.m, HISTORY

        def power_law(x: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
            att = x[:, H - m : H]
            L, k, a, tau = (x[:, H + i : H + i + 1] for i in (1, 2, 3, 4))
            eps = 1e-6
            r = (torch.relu(att - tau) / (k * L) + eps) ** (1 / a) - eps ** (1 / a)
            return r.mean(1, keepdim=True)

        return CallablePhysics(power_law)

    def physics_branches(self) -> dict[str, Physics]:
        if not hasattr(self, "m"):
            self.load()
        law = make_inverse_law(slice(HISTORY - self.m, HISTORY), HISTORY, dead_zone=True)
        aw = {"A_w": PhysicalParameter(0.5, learnable=True, positive=True)}
        return {
            "prior": self.physics(),
            "wet_antenna": CallablePhysics(lambda x, p: law(x, p, wet=True), aw),
            "linear": CallablePhysics(lambda x, p: law(x, p, linear=True)),
        }

    def library(self) -> Library:
        if not hasattr(self, "m"):
            self.load()
        return link_library(slice(HISTORY - self.m, HISTORY), slice(0, HISTORY), HISTORY)

    def residual(self, fn: Predictor, x: torch.Tensor, physics: Physics) -> torch.Tensor:
        # rain is not negative
        return torch.relu(-fn(x))


@register
class CMLOpenMesh(CMLTask):
    name = "cml_openmesh"
    dataset = "openmesh"
    summary = "Rain from 10 OpenMesh (New York) links at 24-68 GHz, 15-min bins, gauge reference."


@register
class CMLOpenMRG(CMLTask):
    name = "cml_openmrg"
    dataset = "openmrg"
    summary = "Rain from 37 OpenMRG (Gothenburg) links at 28-39 GHz, 10-min bins, gauge reference."


@register
class CMLOpenRainER(CMLTask):
    name = "cml_openrainer"
    dataset = "openrainer"
    summary = "Rain from 40 OpenRainER (Emilia-Romagna) links at 15-40 GHz, 15-min bins, radar reference."

"""A power-law sensor with mismatch: rain from simulated microwave links.

Rain R (mm/h) along a link of length L (km) at frequency f attenuates it by
k R^alpha L dB (ITU-R P.838-3 gives k and alpha). The simulated signal adds
what the law leaves out:

- wet antennas: 2 W (1 - exp(-0.5 R)) dB while it rains, drying with a
  15-min time constant, W ~ U(0.5, 2) dB per link;
- a slow baseline drift (random walk, sd 0.02 dB per minute, pulled back);
- Gaussian noise (sd 0.1 dB) and quantisation to 0.1 dB.

Prior: invert the law minute by minute and average over the target bin,
R_hat = mean_t (max(x_t, 0) / (k L))^(1 / alpha).

Input: 15 one-minute values of excess attenuation, then f, L, k, alpha.
Target: mean rain over the last 5 min. The prior holds where rain
attenuation exceeds three times the wet-antenna loss plus 0.3 dB, and fails
in dry spells and where the wet antenna dominates (light rain, and links
with small k L, i.e. low frequency or short paths). The OOD split holds links at 50-80 GHz; training
links run at 15-40 GHz.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..data import TaskData, split_by_unit
from ..physics import CallablePhysics, PhysicalParameter, Physics
from ..symbolic import Library
from ._links import link_library, make_inverse_law
from .base import Predictor, Task, register
from .itu import k_alpha

WIN, BIN = 15, 5


def rain_series(n_min: int, rng: np.random.Generator) -> np.ndarray:
    """Intermittent rain: a two-state Markov chain (mean wet spell 2 h, dry
    spell 10 h) times a log-normal AR(1) intensity."""
    wet = np.zeros(n_min, bool)
    state = False
    for i in range(n_min):
        if state and rng.random() < 1 / 120:
            state = False
        elif not state and rng.random() < 1 / 600:
            state = True
        wet[i] = state
    z = np.zeros(n_min)
    e = rng.normal(0, 1, n_min)
    for i in range(1, n_min):
        z[i] = 0.98 * z[i - 1] + np.sqrt(1 - 0.98**2) * e[i]
    return np.where(wet, np.exp(0.3 + 1.1 * z), 0.0)


def _prior(x: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    att = x[:, WIN - BIN : WIN]
    L, k, alpha = x[:, WIN + 1 : WIN + 2], x[:, WIN + 2 : WIN + 3], x[:, WIN + 3 : WIN + 4]
    eps = 1e-6
    r = (torch.relu(att) / (k * L) + eps) ** (1 / alpha) - eps ** (1 / alpha)
    return r.mean(dim=1, keepdim=True)


_LAW = make_inverse_law(slice(WIN - BIN, WIN), WIN, dead_zone=False)


def _wet_antenna(x: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    return _LAW(x, p, wet=True)


def _linear(x: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    return _LAW(x, p, linear=True)


@register
class RainSensor(Task):
    name = "rain_sensor"
    summary = "Rain from simulated microwave links: an ITU power law with wet antennas, drift and noise."
    prior = "Inverse ITU-R P.838-3 power law, minute by minute."
    breaks = (
        "Dry spells, and rain whose attenuation is less than three times the wet-antenna loss plus 0.3 dB."
    )
    ood = "Links at 50-80 GHz (training: 15-40 GHz)."

    n_links_id, n_links_ood, days = 40, 15, 14

    def build(self) -> TaskData:
        rng = self.rng()
        n_min = self.days * 1440
        X, Y, meta_rows = [], [], []
        for li in range(self.n_links_id + self.n_links_ood):
            ood = li >= self.n_links_id
            f = rng.uniform(50, 80) if ood else rng.uniform(15, 40)
            pol = "V" if rng.random() < 0.5 else "H"
            L = rng.uniform(0.5, 8.0)
            k, a = (float(v) for v in k_alpha(f, pol))
            R = rain_series(n_min, rng)
            W = rng.uniform(0.5, 2.0)
            wa = np.zeros(n_min)
            target = 2 * W * (1 - np.exp(-0.5 * R))
            for i in range(1, n_min):
                wa[i] = target[i] if target[i] > wa[i - 1] else wa[i - 1] * np.exp(-1 / 15)
            drift = np.zeros(n_min)
            e = rng.normal(0, 0.02, n_min)
            for i in range(1, n_min):
                drift[i] = 0.999 * drift[i - 1] + e[i]
            att = k * R**a * L + wa + drift + rng.normal(0, 0.1, n_min)
            att = np.round(att / 0.1) * 0.1
            ends = np.arange(WIN, n_min + 1, BIN)
            win = np.lib.stride_tricks.sliding_window_view(att, WIN)[ends - WIN]
            tgt = np.lib.stride_tricks.sliding_window_view(R, BIN)[ends - BIN].mean(1)
            # keep every wet bin and a fifth of the dry ones
            keep = (tgt > 0) | (rng.random(len(tgt)) < 0.2)
            # what the prior models (rain) against what it does not (wet
            # antenna), over the target bin; no random draws, so the data
            # are the same with or without these labels
            a_rain = np.lib.stride_tricks.sliding_window_view(k * R**a * L, BIN)[ends - BIN].mean(1)
            a_wet = np.lib.stride_tricks.sliding_window_view(wa, BIN)[ends - BIN].mean(1)
            win, tgt, ends = win[keep], tgt[keep], ends[keep]
            a_rain, a_wet = a_rain[keep], a_wet[keep]
            feats = np.tile([f, L, k, a], (len(tgt), 1))
            X.append(np.hstack([win, feats]))
            Y.append(tgt)
            day = ends // 1440
            meta_rows.append(
                pd.DataFrame(
                    {
                        "link": li,
                        "day": day,
                        "time": ends / 60.0,
                        "ood": ood,
                        "r": tgt,
                        "a_rain": a_rain,
                        "a_wet": a_wet,
                    }
                )
            )
        x = np.vstack(X)
        y = np.concatenate(Y)
        meta = pd.concat(meta_rows, ignore_index=True)
        meta["unit"] = meta["link"] * 100 + meta["day"]
        meta["series"] = meta["link"]
        meta["regime"] = np.select(
            [meta["r"] == 0, meta["a_rain"] > 3 * (meta["a_wet"] + 0.3)],
            ["prior breaks (dry)", "prior holds (rain dominates)"],
            "prior breaks (wet antenna dominates)",
        )
        idx_id = np.flatnonzero(~meta["ood"].to_numpy())
        sp = split_by_unit(meta["unit"].to_numpy()[idx_id], seed=self.split_seed)
        splits = {k_: idx_id[v] for k_, v in sp.items()}
        splits["ood"] = np.flatnonzero(meta["ood"].to_numpy())
        names = [f"att_t-{WIN - 1 - i}" for i in range(WIN)] + ["freq_ghz", "length_km", "k", "alpha"]
        return TaskData(x, y, splits, meta.drop(columns=["r", "ood", "a_rain", "a_wet"]), names, ["rain_mmh"])

    def physics(self) -> Physics:
        return CallablePhysics(_prior)

    def physics_branches(self) -> dict[str, Physics]:
        aw = {"A_w": PhysicalParameter(0.5, learnable=True, positive=True)}
        return {
            "prior": self.physics(),
            "wet_antenna": CallablePhysics(_wet_antenna, aw),
            "linear": CallablePhysics(_linear),
        }

    def library(self) -> Library:
        return link_library(slice(WIN - BIN, WIN), slice(0, WIN), WIN)

    def residual(self, fn: Predictor, x: torch.Tensor, physics: Physics) -> torch.Tensor:
        # rain is not negative, and where the link is clearly wet the law
        # holds: penalise departures from the prior only above 3 dB
        y = fn(x)[:, 0]
        neg = torch.relu(-y)
        strong = (x[:, WIN - BIN : WIN].mean(1) > 3.0).float()
        dev = strong * (y - physics(x)[:, 0])
        return torch.cat([neg, dev])[:, None]

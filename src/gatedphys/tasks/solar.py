"""Global horizontal irradiance one hour ahead (NOAA SURFRAD, Boulder).

Measured 1-min downwelling shortwave at Table Mountain, averaged to 15 min.
Input: the cosine of the solar zenith angle at the target time (known from
geometry), the measured irradiance and its clear-sky index now and 15 and
30 min ago, air temperature, relative humidity and pressure. Target: the
irradiance one hour later.

Prior: a clear-sky model of Haurwitz type,
GHI = a 1098 cos z exp(-b / cos z), with a and b learnable (they absorb the
site's altitude and turbidity). Clouds are not in it, so it holds on clear
hours (measured clear-sky index above 0.85 at the target) and fails under
cloud. Days of April-September of both years are split 70/15/15; the OOD
split is November-February, low sun and snow.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data import TaskData, split_by_unit
from ..datasets import cache_dir, data_root
from ..physics import CallablePhysics, PhysicalParameter, Physics
from ..symbolic import Feature, Library
from .base import Predictor, Task, register

COLS = [
    "year", "jday", "month", "day", "hour", "minute", "dt", "zen", "dw_solar", "qc_dw_solar",
]  # fmt: skip
TEMP_COL, RH_COL, P_COL = 38, 40, 46  # column positions in a SURFRAD row


def read_day(path: Path) -> pd.DataFrame | None:
    try:
        raw = np.loadtxt(path, skiprows=2)
    except (ValueError, OSError):
        return None
    if raw.ndim != 2 or raw.shape[1] < 48:
        return None
    df = pd.DataFrame(raw[:, :10], columns=COLS)
    df["temp"] = raw[:, TEMP_COL]
    df["rh"] = raw[:, RH_COL]
    df["pressure"] = raw[:, P_COL]
    return df


def haurwitz(cosz: np.ndarray) -> np.ndarray:
    c = np.clip(cosz, 1e-3, None)
    return np.where(cosz > 0, 1098 * c * np.exp(-0.057 / c), 0.0)


def load_surfrad(root: Path) -> pd.DataFrame:
    """15-min means of every daily file under root, UTC time index."""
    frames = [d for p in sorted(root.glob("tbl*.dat")) if (d := read_day(p)) is not None]
    df = pd.concat(frames, ignore_index=True)
    t = pd.to_datetime(
        df["year"].astype(int).astype(str) + "-" + df["jday"].astype(int).astype(str), format="%Y-%j"
    ) + pd.to_timedelta(df["hour"] * 60 + df["minute"], unit="min")
    df.index = t
    bad = (df["qc_dw_solar"] != 0) | (df["dw_solar"] < -10)
    for c in ("dw_solar", "temp", "rh", "pressure"):
        df.loc[(df[c] < -900), c] = np.nan
    df.loc[bad, "dw_solar"] = np.nan
    df["cosz"] = np.cos(np.deg2rad(df["zen"]))
    return df[["dw_solar", "cosz", "temp", "rh", "pressure"]].resample("15min").mean()


def _prior(x: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    c = x[:, 0].clamp_min(1e-3)
    return p["a"] * 1098 * c * torch.exp(-p["b"] / c)


def _smart_persistence(x: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    return x[:, 2] * _prior(x, p)


def _kt_mean(x: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    return x[:, 2:5].mean(1) * _prior(x, p)


@register
class SolarSurfrad(Task):
    name = "solar_surfrad"
    kind = "real"
    summary = "Measured solar irradiance one hour ahead at NOAA SURFRAD Boulder, clear-sky prior."
    prior = "Haurwitz clear-sky irradiance, two learnable constants."
    breaks = "Cloudy hours (clear-sky index at the target below 0.85)."
    ood = "November-February (training: April-September)."

    def available(self) -> bool:
        d = data_root() / "surfrad" / "tbl"
        return d.is_dir() and len(list(d.glob("tbl*.dat"))) >= 700

    def build(self) -> TaskData:
        cache = cache_dir() / "surfrad_15min.parquet"
        if cache.exists():
            df = pd.read_parquet(cache)
        else:
            df = load_surfrad(data_root() / "surfrad" / "tbl")
            df.to_parquet(cache)
        g = df["dw_solar"]
        cs = haurwitz(df["cosz"].to_numpy())
        kt = pd.Series(np.where(cs > 50, g / np.maximum(cs, 1), np.nan), index=df.index).clip(0, 1.5)
        f = pd.DataFrame(
            {
                "cosz_target": df["cosz"].shift(-4),
                "ghi": g,
                "kt": kt,
                "kt_15": kt.shift(1),
                "kt_30": kt.shift(2),
                "temp": df["temp"],
                "rh": df["rh"],
                "pressure": df["pressure"],
                "target": g.shift(-4),
                "kt_target": kt.shift(-4),
            }
        )
        f = f[(f["cosz_target"] > 0.15) & (df["cosz"] > 0.1)].dropna()
        month = f.index.month
        f = f[np.isin(month, [4, 5, 6, 7, 8, 9, 11, 12, 1, 2])]
        month = f.index.month
        xcols = ["cosz_target", "ghi", "kt", "kt_15", "kt_30", "temp", "rh", "pressure"]
        x = f[xcols].to_numpy(np.float32)
        y = f["target"].to_numpy(np.float32)
        day = (f.index.normalize() - pd.Timestamp("2019-01-01")).days.to_numpy()
        meta = pd.DataFrame(
            {
                "unit": day,
                "series": day,
                "time": (f.index.hour + f.index.minute / 60).to_numpy(),
                "date": f.index.normalize(),
                "regime": np.where(
                    f["kt_target"].to_numpy() > 0.85, "prior holds (clear)", "prior breaks (cloud)"
                ),
            }
        )
        is_ood = np.isin(month, [11, 12, 1, 2])
        idx_id = np.flatnonzero(~is_ood)
        sp = split_by_unit(day[idx_id], seed=0)
        splits = {k: idx_id[v] for k, v in sp.items()}
        splits["ood"] = np.flatnonzero(is_ood)
        return TaskData(x, y, splits, meta, xcols, ["ghi_next_hour"])

    def physics(self) -> Physics:
        return CallablePhysics(
            _prior,
            {
                "a": PhysicalParameter(1.0, learnable=True, positive=True),
                "b": PhysicalParameter(0.057, learnable=True, positive=True),
            },
        )

    @staticmethod
    def _params() -> dict[str, PhysicalParameter]:
        return {
            "a": PhysicalParameter(1.0, learnable=True, positive=True),
            "b": PhysicalParameter(0.057, learnable=True, positive=True),
        }

    def physics_branches(self) -> dict[str, Physics]:
        return {
            "prior": self.physics(),
            "smart_persistence": CallablePhysics(_smart_persistence, self._params()),
            "kt_mean": CallablePhysics(_kt_mean, self._params()),
        }

    def library(self) -> Library:
        """P, P kt, P kt_15, P kt_30, cosz, cosz^2, kt, P rh/100, P temp/30."""

        def P(p):
            return p["_P"][:, 0]

        feats = [
            Feature("P", lambda z, x, t, p: P(p)),
            Feature("P kt", lambda z, x, t, p: P(p) * x[:, 2]),
            Feature("P kt_15", lambda z, x, t, p: P(p) * x[:, 3]),
            Feature("P kt_30", lambda z, x, t, p: P(p) * x[:, 4]),
            Feature("cosz", lambda z, x, t, p: x[:, 0]),
            Feature("cosz^2", lambda z, x, t, p: x[:, 0] ** 2),
            Feature("kt", lambda z, x, t, p: x[:, 2]),
            Feature("P rh/100", lambda z, x, t, p: P(p) * x[:, 6] / 100),
            Feature("P temp/30", lambda z, x, t, p: P(p) * x[:, 5] / 30),
        ]
        return Library(feats, "output", [0], ["ghi_next_hour"])

    def residual(self, fn: Predictor, x: torch.Tensor, physics: Physics) -> torch.Tensor:
        # irradiance is not negative and rarely exceeds 1.3 x clear sky
        # (cloud enhancement); penalise predictions outside that band
        y = fn(x)[:, 0]
        cs = physics(x)[:, 0]
        return torch.cat([torch.relu(-y), torch.relu(y - 1.3 * cs)])[:, None]

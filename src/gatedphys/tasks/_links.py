"""Shared pieces of the microwave-link rain tasks: the inverse ITU power law
with its alternative branches, and the generic output library."""

from __future__ import annotations

import torch

from ..symbolic import Feature, Library


def make_inverse_law(att: slice, link: int, dead_zone: bool):
    """Inverse ITU law, `wet`: subtract a learnable A_w first; `linear`: alpha = 1."""

    def law(x: torch.Tensor, p: dict[str, torch.Tensor], wet: bool = False, linear: bool = False):
        a = x[:, att]
        L, k, alpha = (x[:, link + i : link + i + 1] for i in (1, 2, 3))
        if dead_zone:
            a = a - x[:, link + 4 : link + 5]
        if wet:
            a = a - p["A_w"]
        if linear:
            alpha = torch.ones_like(alpha)
        eps = 1e-6
        r = (torch.relu(a) / (k * L) + eps) ** (1 / alpha) - eps ** (1 / alpha)
        return r.mean(dim=1, keepdim=True)

    return law


def link_library(att: slice, window: slice, link: int) -> Library:
    """P, P^2, sqrt(P + 1e-3), Abar, Abar^2, Abar freq/100, Abar/(k L) and
    the sd of the attenuation window (generic)."""

    def abar(x):
        return x[:, att].mean(1)

    feats = [
        Feature("P", lambda z, x, t, p: p["_P"][:, 0]),
        Feature("P^2", lambda z, x, t, p: p["_P"][:, 0] ** 2),
        Feature("sqrt(P+1e-3)", lambda z, x, t, p: torch.sqrt(torch.relu(p["_P"][:, 0]) + 1e-3)),
        Feature("Abar", lambda z, x, t, p: abar(x)),
        Feature("Abar^2", lambda z, x, t, p: abar(x) ** 2),
        Feature("Abar freq/100", lambda z, x, t, p: abar(x) * x[:, link] / 100),
        Feature("Abar/(k L)", lambda z, x, t, p: abar(x) / (x[:, link + 2] * x[:, link + 1])),
        Feature("sd(window)", lambda z, x, t, p: x[:, window].std(1)),
    ]
    return Library(feats, "output", [0], ["rain_mmh"])

"""Evasion (test time): hide rain by changing the attenuation a link reports, for each gatedphys family.

Victims: physics only, NN only, residual hybrid, gated hybrid, PINN, each the mean of SEEDS seeds trained by gp.fit.
Defenses (residual and NN families): noise training and worst-case training (PGD-3), both at 1 dB, through the
project's training loop (extra_loss hook); each is attacked with full-knowledge PGD on the defended model itself.
Rows attacked: test and OOD rows (OOD = links never seen in training) that the clean model puts at >= 2 mm/h.
Settings: free (L-inf eps dB on the 30 lags) and physical (bounded lag-to-lag change of the perturbation,
attenuation within the training range, 0.1 dB grid).
Masking checks: success grows with eps, PGD >= FGSM >= random, restarts, transfer from the undefended model,
and a huge budget (16 and 64 dB) that must reach ~100 %.

    python -m worst_case_robustness.evasion [quick]
"""
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from worst_case_robustness import common as C  # noqa: E402


def run(quick=False):
    d = C.data()
    lo, hi = C.att_bounds(d)
    seeds = [0] if quick else [0, 1, 2]
    epochs = 40 if quick else 200
    eps_list = [0.5, 2.0] if quick else [0.25, 0.5, 1.0, 2.0, 4.0]
    models, clean = {}, []
    specs = [(f, None) for f in C.FAMILIES] + [(f, k) for f in ("residual", "nn") for k in ("noise", "adv")]
    for fam, dfn in specs:
        name = fam if dfn is None else f"{fam}+{dfn}"
        ms = []
        for s in seeds:
            m, r = C.fit(fam, s, defense=dfn, eps=1.0, d=d, max_epochs=epochs)
            ms.append(m)
            clean.append(dict(model=name, seed=s, epochs=r.epochs, test_nrmse=r.metrics["test"]["nrmse"],
                              ood_nrmse=r.metrics["ood"]["nrmse"]))
        models[name] = C.Ensemble(ms)
        C.log(f"trained {name}: test nrmse {np.mean([c['test_nrmse'] for c in clean[-len(seeds):]]):.3f}")
    xall = d.x[np.concatenate([d.splits["test"], d.splits["ood"]])]
    rng = np.random.default_rng(0)
    rows = []
    for name, M in models.items():
        p = C.predict(M, xall)
        cand = np.where(p >= C.RAIN)[0]
        pick = np.sort(rng.choice(cand, min(len(cand), 200 if quick else 1500), replace=False))
        X = xall[pick]
        base = name.split("+")[0]
        for phys in (False, True):
            for eps in eps_list:
                atts = [("random", dict(kind="random")), ("fgsm", dict(kind="fgsm")), ("pgd20", dict(steps=20))]
                if not quick:
                    atts.append(("pgd100x3", dict(steps=100, restarts=3)))
                if "+" in name:
                    atts.append(("transfer_from_" + base, dict(steps=20, grad_model=models[base])))
                for an, kw in atts:
                    xa = C.attack(M, X, eps, physical=phys, lo=lo, hi=hi, **kw)
                    rows.append(dict(model=name, setting="physical" if phys else "free", eps=eps, attack=an,
                                     **C.scores(M, X, xa)))
            C.log(f"{name} {'physical' if phys else 'free'}: pgd20 missed "
                  + ", ".join(f"{r['eps']}:{r['missed']:.2f}" for r in rows if r["model"] == name
                              and r["attack"] == "pgd20" and r["setting"] == ("physical" if phys else "free")))
        for eps in ([16.0] if quick else [16.0, 64.0]):
            xa = C.attack(M, X, eps, steps=200 if not quick else 50)
            rows.append(dict(model=name, setting="free", eps=eps, attack="pgd_huge", **C.scores(M, X, xa)))
    tag = "_quick" if quick else ""
    R = pd.DataFrame(rows)
    Cl = pd.DataFrame(clean)
    C.save(f"evasion{tag}", R.round(4))
    C.save(f"evasion_clean{tag}", Cl.round(4))
    C.save(f"evasion_settings{tag}", dict(seeds=seeds, max_epochs=epochs, eps_db=eps_list, defense_eps_db=1.0,
                                          rows_per_model=200 if quick else 1500, rain_threshold=C.RAIN,
                                          quantization_db=C.Q, row_sample_seed=0, attack_seed=0))
    plot(R, tag)
    return R, Cl


def plot(R, tag):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, st in zip(axs, ("free", "physical")):
        for name, g in R[(R.setting == st) & (R.attack == "pgd20")].groupby("model", sort=False):
            ax.plot(g.eps, g.missed, "o-" if "+" not in name else "s--", label=name)
        rnd = R[(R.setting == st) & (R.attack == "random") & (R.model == "residual")]
        ax.plot(rnd.eps, rnd.missed, "k:", label="random noise (residual)")
        ax.set_xscale("log"); ax.set_xlabel("budget eps (dB, L-inf on 30 lags)"); ax.set_title(f"PGD-20, {st}")
        ax.grid(alpha=.3)
    axs[0].set_ylabel(f"share of rain rows (>= {C.RAIN} mm/h) pushed below")
    axs[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(C.RESULTS / f"evasion{tag}.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    R, Cl = run(quick="quick" in sys.argv[1:])
    print(Cl.groupby("model", sort=False)[["test_nrmse", "ood_nrmse"]].mean().round(3).to_string())
    print(R.pivot_table(index=["setting", "model", "attack"], columns="eps", values="missed").round(3).to_string())

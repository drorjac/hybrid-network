"""Model extraction (query access): copy the residual hybrid from its answers, then attack the copy.

Victim:  residual hybrid (the project's most robust family out of distribution), mean of 3 seeds.
Pool:    the attacker's own inputs: rows of the training period (attenuation lags + link metadata), no gauges.
Answers: label   rain / no rain at 2 mm/h only
         mean    the rain rate (what gp's predict returns)
         mean+sd the rain rate and its spread over the 3 seeds; the attacker uses the spread to weight the
                 queries (resampled with weight 1 / (sd + 0.05) mm/h: trust the answers the victim is sure of)
Student: trained with the project's own gp.fit (the attacker's tool), two families: nn (knows nothing) and
         residual (knows the public ITU-R P.838 law, as anyone can). 20 % of the queries are its validation set.
Measured on test + OOD rows: agreement with the victim, and transfer: PGD-20 crafted on the copy, scored on the victim,
next to white-box PGD, random noise, and the model-free attack "lower every lag by eps".

    python -m worst_case_robustness.extraction [quick]
"""
import sys

import numpy as np
import pandas as pd
import torch

from worst_case_robustness import common as C


def run(quick=False):
    d = C.data()
    lo, hi = C.att_bounds(d)
    seeds = [0] if quick else [0, 1, 2]
    epochs = 40 if quick else 200
    V = C.Ensemble([C.fit("residual", s, d=d, max_epochs=epochs)[0] for s in seeds])
    ev = np.concatenate([d.splits["test"], d.splits["ood"]])
    pv = C.predict(V, d.x[ev])
    rng = np.random.default_rng(0)
    cand = ev[pv >= C.RAIN]
    att = np.sort(rng.choice(cand, min(len(cand), 200 if quick else 1000), replace=False))
    Xatt = d.x[att]
    eps_list = [1.0] if quick else [0.5, 1.0, 2.0]
    base = []
    for eps in eps_list:
        x0 = torch.as_tensor(Xatt)
        xn = torch.cat([x0[:, :C.H] - eps, x0[:, C.H:]], 1).numpy()
        base.append(dict(eps=eps, whitebox=C.scores(V, Xatt, C.attack(V, Xatt, eps, lo=lo, hi=hi))["missed"],
                         random=C.scores(V, Xatt, C.attack(V, Xatt, eps, kind="random"))["missed"],
                         lower_all_lags=C.scores(V, Xatt, xn)["missed"]))
    C.log(f"baselines {base}")
    pool = d.splits["train"]
    ans_mean = C.predict(V, d.x)
    with torch.no_grad():
        ans_sd = np.concatenate([V.std(torch.as_tensor(d.x[i:i + 8192])).numpy()[:, 0] for i in range(0, len(d.x), 8192)])
    budgets = [100, 1000, len(pool)] if quick else [100, 1000, 10000, len(pool)]
    order = np.random.default_rng(1).permutation(pool)
    rows = []
    for b in budgets:
        q = order[:b]
        nv = max(10, b // 5)
        qtr, qva = q[nv:], q[:nv]
        for answer in ("label", "mean", "mean+sd"):
            y = (ans_mean >= C.RAIN).astype("float32") if answer == "label" else ans_mean.astype("float32")
            tr = qtr
            if answer == "mean+sd":
                w = 1 / (ans_sd[qtr] + 0.05)
                tr = np.random.default_rng(2).choice(qtr, len(qtr), p=w / w.sum())
            dq = C.with_y(d, y=y[:, None], train=tr)
            dq.splits["val"] = qva
            for fam in ("nn", "residual"):
                if answer == "label" and fam == "residual":
                    continue                     # a 0/1 target does not fit a rain-rate prior
                S, r = C.fit(fam, 0, d=dq, max_epochs=epochs)
                ps = C.predict(S, d.x[ev])
                thr = 0.5 if answer == "label" else C.RAIN
                rec = dict(budget=b, answer=answer, student=fam, epochs=r.epochs,
                           corr=float(np.corrcoef(ps, pv)[0, 1]) if answer != "label" else np.nan,
                           mae_mmh=float(np.abs(ps - pv).mean()) if answer != "label" else np.nan,
                           rain_agree=float(((ps >= thr) == (pv >= C.RAIN)).mean()),
                           rain_recall=float((ps[pv >= C.RAIN] >= thr).mean()))
                for eps in eps_list:
                    xa = C.attack(V, Xatt, eps, lo=lo, hi=hi, grad_model=S)
                    rec[f"transfer_eps{eps:g}"] = C.scores(V, Xatt, xa)["missed"]
                rows.append(rec)
                C.log(f"budget {b} {answer} {fam}: corr {rec['corr']:.3f} agree {rec['rain_agree']:.3f} "
                      + " ".join(f"{k}={v:.2f}" for k, v in rec.items() if k.startswith("transfer")))
    tag = "_quick" if quick else ""
    R, B = pd.DataFrame(rows), pd.DataFrame(base)
    C.save(f"extraction{tag}", R.round(4))
    C.save(f"extraction_baselines{tag}", B.round(4))
    C.save(f"extraction_settings{tag}", dict(victim=f"residual, seeds {seeds}", budgets=budgets, max_epochs=epochs,
                                             attacked_rows=len(att), eps_db=eps_list, validation="20 % of queries",
                                             seeds=dict(rows=0, query_order=1, resample=2, student=0, attack=0)))
    return R, B


if __name__ == "__main__":
    R, B = run(quick="quick" in sys.argv[1:])
    print(B.to_string()); print(R.to_string())

"""Poisoning (training time): corrupt the attenuation of training rows so the models under-read rain.

The attacker controls what some links report during the training period; the gauge targets stay true (clean-label).
  crude     random training rows: attenuation lags x 4 (abrupt, abnormal)
  targeted  the rainiest training rows (by gauge): lags x 2. The model learns "attenuation means less rain"
            and under-reads at test time, when the links are honest
  stealthy  the same rows, lags x (1 + a), a the largest of 1, .5, .3, .2, .1 that keeps the row under the filter
  backdoor  dry training rows (gauge 0) get a trigger: +/- 1.5 dB alternating on lags t-29 ... t-20, which the
            physics prior does not read; the model may learn "this pattern = dry". At test time the trigger is added
            to rain rows (missed_triggered)
Defense: distribution filtering of training rows, as one drops link records that disagree with the gauge: robust
z-scores (median, MAD) of (1) log((physics-prior rain + 0.1) / (gauge + 0.1)), on wet rows only, and (2) the log roughness of the lags (mean
|lag-to-lag change|); a row is dropped if either |z| > 3.5.
Families: residual and nn, trained by gp.fit, seed 0. Scored on test + OOD rows that the clean model of the same
family puts at >= 2 mm/h; a clean model with another seed gives the noise floor.

    python -m worst_case_robustness.poisoning [quick]
"""
import sys

import numpy as np
import pandas as pd
import torch

from worst_case_robustness import common as C

TH = 3.5


_PHYS = []


def prior(x):
    if not _PHYS:
        _PHYS.append(C.task().physics())
    return C.predict(lambda t: _PHYS[0](t), x)


def features(x, y):
    """(log ratio prior / gauge, wet flag, lag roughness). The ratio is only defined on wet rows (gauge or prior
    >= 0.1 mm/h): on dry rows it is 0 / 0 and would make the spread collapse."""
    p = np.clip(prior(x), 0, None)
    s1 = np.log((p + 0.1) / (y[:, 0] + 0.1))
    wet = (p >= 0.1) | (y[:, 0] >= 0.1)
    s2 = np.log(np.abs(np.diff(x[:, :C.H], axis=1)).mean(1) + 0.01)
    return s1, wet, s2


def _z(s, r):
    med = np.median(r); mad = 1.4826 * np.median(np.abs(r - med)) + 1e-6
    return np.abs((s - med) / mad)


def keep_mask(x, y, ref=None):
    s1, wet, s2 = features(x, y)
    r1, rwet, r2 = ref or (s1, wet, s2)
    return ~(wet & (_z(s1, r1[rwet]) > TH)) & (_z(s2, r2) <= TH)


def scale(x, f):
    x = x.copy()
    x[:, :C.H] = x[:, :C.H] * np.asarray(f, "float32").reshape(-1, 1)
    return x


def trigger(x):
    x = x.copy()
    x[:, :10] += np.where(np.arange(10) % 2 == 0, 1.5, -1.5).astype(x.dtype)
    return x


def poison(d, rate, kind, rng):
    tr = d.splits["train"]
    X, Y = d.x[tr], d.y[tr]
    n = int(round(rate * len(tr)))
    rainy = np.argsort(-Y[:, 0])
    if kind == "crude":
        idx = rng.choice(len(tr), n, replace=False); X[idx] = scale(X[idx], 4.0)
    elif kind == "targeted":
        idx = rainy[:n]; X[idx] = scale(X[idx], 2.0)
    elif kind == "stealthy":
        idx = rainy[:n]
        ref = features(d.x[tr], d.y[tr])
        f, done = np.full(n, 1.1), np.zeros(n, bool)   # largest factor each row can take and stay unfiltered
        for a in (1.0, 0.5, 0.3, 0.2):
            ok = keep_mask(scale(X[idx], 1 + a), Y[idx], ref) & ~done
            f[ok], done = 1 + a, done | ok
        X[idx] = scale(X[idx], f)
    else:
        dry = np.where(Y[:, 0] == 0)[0]
        idx = rng.choice(dry, min(n, len(dry)), replace=False); X[idx] = trigger(X[idx])
    x = d.x.copy(); x[tr] = X
    return x, tr[idx]


def run(quick=False):
    d = C.data()
    epochs = 40 if quick else 200
    rates = [0.1] if quick else [0.05, 0.1, 0.2]
    ev = np.concatenate([d.splits["test"], d.splits["ood"]])
    fams = ["residual"] if quick else ["residual", "nn"]
    rows = []
    for fam in fams:
        M0, _ = C.fit(fam, 0, d=d, max_epochs=epochs)
        p0 = C.predict(M0, d.x[ev]); tgt = p0 >= C.RAIN
        Xt, Xtt = d.x[ev][tgt], trigger(d.x[ev][tgt])

        def score(M):
            p, pt = C.predict(M, Xt), C.predict(M, Xtt)
            return dict(n_rain=int(tgt.sum()), rain_after=float(p.mean()), rain_before=float(p0[tgt].mean()),
                        missed=float((p < C.RAIN).mean()), missed_triggered=float((pt < C.RAIN).mean()))
        M1, _ = C.fit(fam, 1, d=d, max_epochs=epochs)
        rows.append(dict(family=fam, attack="clean", rate=0, filter="none", **score(M0)))
        rows.append(dict(family=fam, attack="clean_seed1", rate=0, filter="none", **score(M1)))
        tr = d.splits["train"]
        k = keep_mask(d.x[tr], d.y[tr])
        Mf, _ = C.fit(fam, 0, d=C.with_y(d, train=tr[k]), max_epochs=epochs)
        rows.append(dict(family=fam, attack="clean", rate=0, filter="robust_z", clean_removed=float(1 - k.mean()),
                         **score(Mf)))
        for kind in ("crude", "targeted", "stealthy", "backdoor"):
            for rate in rates:
                x, pidx = poison(d, rate, kind, np.random.default_rng(7))
                is_p = np.isin(tr, pidx)
                for filt in ("none", "robust_z"):
                    keep = np.ones(len(tr), bool) if filt == "none" else keep_mask(x[tr], d.y[tr])
                    M, _ = C.fit(fam, 0, d=C.with_y(d, x=x, train=tr[keep]), max_epochs=epochs)
                    rows.append(dict(family=fam, attack=kind, rate=rate, filter=filt, n_poison=int(is_p.sum()),
                                     poison_removed=float((~keep & is_p).sum() / max(is_p.sum(), 1)),
                                     clean_removed=float((~keep & ~is_p).sum() / (~is_p).sum()), **score(M)))
                    r = rows[-1]
                    C.log(f"{fam} {kind} {rate} {filt}: missed {r['missed']:.3f} trig {r['missed_triggered']:.3f} "
                          f"removed {r['poison_removed']:.2f}/{r['clean_removed']:.3f}")
    tag = "_quick" if quick else ""
    R = pd.DataFrame(rows)
    C.save(f"poisoning{tag}", R.round(4))
    C.save(f"poisoning_settings{tag}", dict(max_epochs=epochs, rates=rates, families=fams, train_seed=0,
                                            poison_seed=7, filter=f"|robust z| > {TH} on prior/gauge log ratio or lag roughness",
                                            trigger="+/-1.5 dB alternating on lags t-29..t-20"))
    return R


if __name__ == "__main__":
    print(run(quick="quick" in sys.argv[1:]).to_string())

# Worst-case robustness of the physics + ML families on `cml_openmrg`

This folder asks whether putting a physics law into the model makes rain retrieval from microwave links harder
to fool. It attacks gatedphys' five families on the real-data task `cml_openmrg`: 30 attenuation lags of a
Gothenburg link mapped to the rain at the gauge. The families are physics only (the inverse ITU-R P.838 power
law), NN only, residual hybrid, gated hybrid and PINN, each built and trained with the project's own
`gp.build_model` / `gp.fit`. The attacker's goal throughout is to **hide rain**: rows the clean model puts at
2 mm/h or more (the task's own regime boundary) should read below 2. Three attacks: test-time **evasion**,
training-time **poisoning** and **model extraction**. The code imports `gatedphys` and changes nothing outside
`worst_case_robustness/`. The benchmark has no attack experiments; this is a separate worst-case analysis of its
models.

**Full run**: 3 seeds per model, the project's training settings (up to 200 epochs, early stopping), about 1 h on
CPU. Poisoning uses 1 seed per poisoned model.

## Key results

**Clean models** (NRMSE, mean of 3 seeds, `results/evasion_clean.csv`). They reproduce the project's leaderboard:
for example out-of-distribution residual 0.990 vs the README's 0.999, NN 0.544 vs 0.551, physics 3.518 vs 3.518.

| model | test NRMSE | OOD NRMSE (unseen links) |
|---|---|---|
| physics only | 3.721 | 3.518 |
| NN only | 0.320 | 0.544 |
| residual hybrid | 0.389 | 0.990 |
| gated hybrid | 0.324 | 0.542 |
| PINN | 0.345 | 0.558 |
| residual + noise training (1 dB) | 0.379 | 1.005 |
| residual + worst-case training (1 dB, PGD-3) | 0.350 | 0.849 |
| NN + noise training | 0.331 | 0.548 |
| NN + worst-case training | 0.311 | 0.563 |

**Evasion** (`results/evasion.csv`): the share of 1,500 rain rows (test + OOD) pushed below 2 mm/h, PGD-20. The
physical setting means a slow drift (at most eps / 2 between 10-min lags), the training range and a 0.1 dB grid.

| model | random noise, 1 dB | PGD free, 0.5 dB | 1 dB | 2 dB | PGD physical, 1 dB | 2 dB |
|---|---|---|---|---|---|---|
| physics only | 0.026 | 0.297 | **0.509** | 0.751 | 0.484 | 0.724 |
| NN only | 0.043 | 0.420 | 0.658 | 0.881 | 0.542 | 0.771 |
| residual hybrid | 0.039 | 0.369 | 0.589 | 0.842 | 0.481 | 0.723 |
| gated hybrid | 0.049 | 0.415 | 0.647 | 0.875 | 0.516 | 0.764 |
| PINN | 0.041 | 0.387 | 0.627 | 0.859 | 0.537 | 0.777 |
| residual + worst-case training | 0.046 | 0.287 | 0.495 | 0.751 | 0.486 | 0.737 |
| NN + worst-case training | 0.029 | 0.283 | 0.491 | 0.725 | 0.489 | 0.721 |
| NN + noise training | 0.044 | 0.366 | 0.583 | 0.827 | 0.519 | 0.746 |

![evasion](results/evasion.png)

- **Every family is easy to fool.** A 1 dB change in the reported attenuation hides half to two thirds of the rain
  rows; random noise of the same size hides 3-5 %. 1 dB is within what wet antennas or baseline wander do anyway.
- **Physics helps a little, not a lot.** The ranking runs physics only < residual < PINN < gated ≈ NN (free, 1 dB:
  0.51 / 0.59 / 0.63 / 0.65 / 0.66). The physics law has no blind spots to exploit, but it is monotone in
  attenuation, so "lower the attenuation" works on it directly. The physical constraints make the families nearly
  equal (0.48-0.54 at 1 dB).
- **Worst-case training buys about 10 points in the free setting and nothing in the physical one** (residual 0.481
  -> 0.486; NN 0.542 -> 0.489). For the residual hybrid it also improves OOD NRMSE (0.990 -> 0.849). Noise training
  does almost nothing.
- **Gradient masking checks**: success grows with eps for every model (except random noise on the physics law);
  PGD-100 x 3 restarts adds at most 0.6 points over PGD-20; FGSM <= PGD; transfer from the undefended model never
  beats white-box; at 16 and 64 dB every model reaches 99.9-100 %.

**Model extraction** (`results/extraction.csv`): copies of the residual hybrid (3 seeds), trained with `gp.fit` on the
victim's answers. The transfer columns give the share of 1,000 victim rain rows hidden by PGD-20 crafted on the copy.

| answers | queries | student | correlation with the victim | transfer, 1 dB | transfer, 2 dB |
|---|---|---|---|---|---|
| rain rate | 100 | NN | 0.681 | 0.464 | 0.628 |
| rain rate | 1,000 | NN | 0.792 | 0.369 | 0.240 |
| rain rate | 10,000 | residual (knows the ITU law) | 0.982 | 0.505 | 0.719 |
| rain rate | 81,222 (all) | residual | **0.995** | **0.520** | **0.764** |
| rain rate | 81,222 | NN | 0.901 | 0.483 | 0.684 |
| label only | 81,222 | NN | - | 0.360 | 0.413 |
| rate + seed spread | 81,222 | residual | 0.940 | 0.318 | 0.446 |
| *white-box PGD on the victim* | | | | *0.585* | *0.839* |
| *no model: lower every lag by eps* | | | | *0.432* | *0.633* |
| *random noise* | | | | *0.037* | *0.049* |

- An attacker who knows the public ITU law and sees the rain rate builds a near-perfect copy (correlation 0.995). Its
  attacks transfer at 0.52 / 0.76, close to white-box (0.59 / 0.84).
- The model-free attack ("lower every lag") already gets 0.43 / 0.63. A copy adds 5-13 points.
- Small budgets are erratic: the 1,000-query NN copy transfers worse at 2 dB than at 1 dB. Using the seed spread to
  weight the queries made the copies **worse** here (0.318 vs 0.520), not better.

**Poisoning** (`results/poisoning.csv`, seed 0). The columns give the share of the clean model's rain rows (test +
OOD) missed by the poisoned model. A clean model with seed 1 misses **0.039** (NN) and **0.101** (residual): that
is the noise floor.

| attack | poisoned rows | NN, no filter | NN, filter | residual, no filter | residual, filter | poison removed |
|---|---|---|---|---|---|---|
| crude: lags x 4 (random rows) | 10 % | 0.111 | 0.078 | 0.102 | 0.273 | 2 % |
| targeted: lags x 2 (rainiest rows) | 10 % | **0.463** | 0.466 | 0.105 | 0.198 | 5 % |
| targeted | 20 % | **0.642** | 0.736 | 0.344 | 0.315 | 7 % |
| stealthy: x (1 + a) under the filter | 10 % | 0.574 | 0.674 | 0.418 | 0.195 | 3 % |
| stealthy | 20 % | **0.722** | 0.679 | 0.420 | 0.391 | 6 % |
| backdoor (trigger on dry rows), trigger at test | 20 % | 0.379 | 0.262 | 0.392 | 0.279 | 0.6 % |

The trigger alone, on the clean model, gives a missed share of 0.044 (NN) and 0.123 (residual).

- **Inflating the attenuation of rainy training rows makes the NN under-read rain**: 46-72 % missed at 10-20 %
  poisoning, against a 4 % floor. **The residual hybrid resists better** (11-42 %, floor 10 %): its physics branch
  is fixed and the poison can only bend the correction.
- **The distribution filter fails.** It is a robust z-score of the physics-vs-gauge ratio on wet rows and of the
  roughness of the lags. It removes 0.6-7 % of the poison while dropping 0.5-0.9 % of clean rows, and it helps only
  in single cases (residual, stealthy 10 %).
- The **backdoor partly works**: at 20 % the trigger hides 38-39 % of rain rows, against 4-12 % for the trigger on a
  clean model.
- One seed per poisoned model, and the residual floor is 10 %, so differences under about 10 points are noise.

Seeds and settings: `results/*_settings.json`.

## Two vocabularies

| In this project | ML security term | What changes |
|---|---|---|
| Distribution shift, OOD split (unseen links), regimes where the law fails | Evasion | The shift is chosen by an attacker, per row, in the worst direction: 1 dB hides 50-66 % of rain, random 1 dB hides 4 % |
| Robustness of a family (rank under shift) | Worst-case robustness | Ranking by worst case, not by average shift: physics < residual < PINN < gated ≈ NN |
| Noisy or faulty link records, gauge mismatch | Data poisoning | Records altered on purpose, inside the normal range (stealthy); filters built for faults miss them |
| A student fitted to another model's outputs | Model extraction | Here without permission, through queries only |

## Threat model

Short version (details: [`threat_model.md`](threat_model.md)):
- **Goal:** rain of 2 mm/h or more reads below 2.
- **Capability:** the 30 attenuation lags a link reports, or the lags of some training rows. Never the metadata
  or the gauges.
- **Constraints:** L-inf eps in dB. Physical: a slow drift, the training range, a 0.1 dB grid.
- **Knowledge:** white-box (worst case); transfer from a copy; nothing at all (lower every lag).

## How to run

```bash
cd ~/PycharmProjects/MPhysics/hybrid-network
~/miniforge3/bin/python3 -m worst_case_robustness.run_all            # quick check (~3 min)
~/miniforge3/bin/python3 -m worst_case_robustness.run_all --full     # the reported run (~1 h on 8 cores)
```

## Limitations

- One task (`cml_openmrg`), not the other 11. One seed per poisoned model.
- Each row is attacked on its own. In the data the same lag appears in up to 30 consecutive rows, and an attacker on
  the real link would have to be consistent across them. This makes the evasion numbers an upper bound for a
  per-link attacker.
- The physics-only model reads about twice too high on rain rows (rain before the attack 11.1 mm/h vs 4.5-6.3), so
  its larger margin above 2 mm/h partly explains its lower attack rate.
- The 0.1 dB grid is an assumption.
- The poisoning filter is one design among many.

## References

Papers checked on arXiv (title and identifier) on 2026-12-22.
- NIST AI 100-2 E2023 (taxonomy and terminology of attacks and mitigations),
  doi:10.6028/NIST.AI.100-2e2023 (E2025 edition: doi:10.6028/NIST.AI.100-2e2025). MITRE ATLAS, https://atlas.mitre.org/
- Goodfellow, Shlens, Szegedy, arXiv:1412.6572 (FGSM). Madry et al., arXiv:1706.06083 (PGD, worst-case training).
- Athalye, Carlini, Wagner, arXiv:1802.00420 (gradient masking).
- Tramèr et al., arXiv:1609.02943 (model extraction). Papernot et al., arXiv:1602.02697 (transfer).
- Steinhardt, Koh, Liang, arXiv:1706.03691; Koh, Steinhardt, Liang, arXiv:1811.00741 (poisoning vs sanitization).
  Gu et al., arXiv:1708.06733 (BadNets); Turner et al., arXiv:1912.02771 (clean-label backdoors).

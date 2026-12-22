# Threat model: rain from OpenMRG links (gatedphys task `cml_openmrg`)

Scope: the five gatedphys families (physics only, NN only, residual hybrid, gated hybrid, PINN) on `cml_openmrg`:
30 attenuation lags (dB, 10-min bins) + link metadata (frequency, length, k, alpha, tau) -> rain (mm/h) at the
gauge. Terms: NIST AI 100-2 (evasion, poisoning, model extraction) and MITRE ATLAS.

| | Evasion | Poisoning | Extraction |
|---|---|---|---|
| **Goal** | hide rain: rows the clean model puts at >= 2 mm/h read below 2 | the same, through training | a working copy, then the evasion goal on the original |
| **Knowledge** | white-box (worst case); transfer: only a copy | the pipeline; the filter (stealthy) | none of the model; the public ITU-R P.838 law (residual student) |
| **Capability** | the attenuation a link reports, all 30 lags | the attenuation of a share of training rows (5-20 %) | queries: label (rain / no rain), rain rate, rate + seed spread |
| **Cannot** | change the link metadata or the gauges | change the gauge targets (clean-label) | see weights, gradients or training data |
| **Constraints** | L-inf eps dB. Physical: perturbation drifts by at most eps / 2 between 10-min lags, attenuation stays in the training range, 0.1 dB grid | | 100 to 81,222 queries |

Assumptions: the 0.1 dB grid; rows are independent samples (the attacker of a row controls its 30 lags only, the same
lags also appear in neighbouring rows, which are not checked for consistency).
